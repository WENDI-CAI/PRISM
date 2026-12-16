"""Strict chemistry-only symmetry/Wyckoff predictor, trained independently from scratch.

The model accepts only PUBLIC_GRAPH_KEYS. No observation, spectral encoder,
diffraction-derived statistic, or reference-geometry tensor enters its forward.
Crystallographic output heads and chemical graph encoding match the PXRD model.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from prism.symmetry.dataset import PUBLIC_GRAPH_KEYS
from prism.symmetry.predictor import (
    EnhancedChemicalGraphEncoder, SymmetryWyckoffPredictor,
    _build_crystallographic_sg_tables, _build_extended_sg_tables,
    NUM_LAUE_CLASSES, NUM_BRAVAIS_LATTICES, Z_CLASSES,
    NUM_WYCKOFF_DOF, NUM_SITE_POINT_GROUPS, MAX_PLACEMENT_COPIES,
)

NO_PXRD_PREDICTOR_VERSION = "prism-symmetry-wyckoff-chemistry-only"


@dataclass
class ChemistryOnlySymmetryConfig:
    version: str = NO_PXRD_PREDICTOR_VERSION
    d_model: int = 512
    graph_layers: int = 4
    fusion_layers: int = 16
    fusion_ffn: int = 2048
    heads: int = 8
    graph_message_chunk: int = 8192
    dropout: float = 0.05
    norm_first: bool = False


class ChemistryOnlySymmetryPredictor(nn.Module):
    """A standalone model whose callable input is exclusively a public graph."""

    is_no_pxrd = True
    z_logits = SymmetryWyckoffPredictor.z_logits
    wyckoff_logits_for_sg = SymmetryWyckoffPredictor.wyckoff_logits_for_sg
    joint = SymmetryWyckoffPredictor.joint
    encode_graph = SymmetryWyckoffPredictor.encode_graph

    def __init__(self, cfg: ChemistryOnlySymmetryConfig | None = None):
        super().__init__()
        self.cfg = cfg or ChemistryOnlySymmetryConfig()
        if self.cfg.version != NO_PXRD_PREDICTOR_VERSION:
            raise ValueError("Unsupported chemistry-only predictor version")
        d = int(self.cfg.d_model)
        self.graph = EnhancedChemicalGraphEncoder(d, self.cfg.graph_layers, self.cfg.graph_message_chunk)
        self.cls = nn.Parameter(torch.randn(d) * 0.02)
        self.size = nn.Sequential(nn.Linear(2, d), nn.SiLU(), nn.Linear(d, d))
        self.type_emb = nn.Embedding(2, d)
        layer = nn.TransformerEncoderLayer(
            d, self.cfg.heads, self.cfg.fusion_ffn,
            dropout=self.cfg.dropout, batch_first=True,
            norm_first=bool(self.cfg.norm_first), activation="gelu",
        )
        self.fusion = nn.TransformerEncoder(layer, self.cfg.fusion_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head_system = nn.Linear(d, 7)
        self.head_laue = nn.Linear(d, NUM_LAUE_CLASSES)
        self.head_bravais = nn.Linear(d, NUM_BRAVAIS_LATTICES)
        self.head_centro = nn.Linear(d, 2)
        self.hier_weights = nn.Parameter(torch.tensor([0.5, 0.0, 0.0, 0.0]))
        self.head_sg = nn.Linear(d, 231)
        self.head_z = nn.Linear(d, Z_CLASSES)
        self.z_given_sg = nn.Parameter(torch.zeros(231, Z_CLASSES))
        self.sg_query = nn.Embedding(231, 64)
        self.z_inter = nn.Linear(d, 64 * Z_CLASSES)
        self.z_compat_proj = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 1))
        self.z_ext_compat_proj = nn.Sequential(
            nn.Linear(8, 32), nn.SiLU(), nn.LayerNorm(32), nn.Linear(32, 1),
        )
        nn.init.zeros_(self.z_ext_compat_proj[-1].weight)
        nn.init.zeros_(self.z_ext_compat_proj[-1].bias)
        self.vol_z_gate = nn.Parameter(torch.tensor(0.0))
        self.head_vpa = nn.Linear(d, 1)
        self.head_vpa_logstd = nn.Linear(d, 1)
 # A chemical estimate of cell-volume excess over V_atom * N_formula.
        self.head_cell_vol = nn.Sequential(
            nn.Linear(d, d // 2), nn.SiLU(), nn.LayerNorm(d // 2), nn.Linear(d // 2, 1),
        )
        self.sg_wyck_emb = nn.Embedding(231, d)
        self.wyck_mlp = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.LayerNorm(d))
        self.wyck_sg_desc_proj = nn.Sequential(
            nn.Linear(10, d), nn.SiLU(), nn.LayerNorm(d), nn.Linear(d, d),
        )
        nn.init.zeros_(self.wyck_sg_desc_proj[-1].weight)
        nn.init.zeros_(self.wyck_sg_desc_proj[-1].bias)
        self.head_comp_dof = nn.Linear(d, NUM_WYCKOFF_DOF)
        self.head_comp_site_pg = nn.Linear(d, NUM_SITE_POINT_GROUPS)
        self.head_comp_placements = nn.Linear(d, MAX_PLACEMENT_COPIES)

        sg_sys, sg_order, sg_min_mult, valid_dof, valid_pg = _build_crystallographic_sg_tables()
        ext = _build_extended_sg_tables()
        buffers = {
            "sg_to_system": sg_sys, "sg_order": sg_order, "sg_min_mult": sg_min_mult,
            "sg_valid_dof": valid_dof, "sg_valid_pg": valid_pg,
            "sg_to_laue": ext["sg_laue"], "sg_to_bravais": ext["sg_bravais"],
            "sg_to_centro": ext["sg_centro"], "sg_sohncke": ext["sg_sohncke"],
            "sg_mult_gcd": ext["sg_mult_gcd"], "sg_desc": ext["sg_desc"],
            "sg_valid_dof_anchor": ext["valid_dof_anchor"],
            "sg_valid_pg_anchor": ext["valid_pg_anchor"],
        }
        for name, value in buffers.items():
            self.register_buffer(name, value, persistent=False)
        self.wyck_anchor_bias = nn.Parameter(torch.tensor(-5.0))

    @staticmethod
    def _validate_graph(graph: dict) -> int:
        if not isinstance(graph, dict) or set(graph) != PUBLIC_GRAPH_KEYS:
            raise ValueError("Chemistry-only forward requires exactly PUBLIC_GRAPH_KEYS")
        if any(not isinstance(value, Tensor) for value in graph.values()):
            raise TypeError("Public graph values must be tensors")
        mb = graph["mol_batch"]
        if mb.ndim != 1 or not mb.numel():
            raise ValueError("Each batch must contain at least one chemical component")
        batch_size = int(mb.max().item()) + 1
        if int(mb.min().item()) != 0 or torch.bincount(mb, minlength=batch_size).eq(0).any():
            raise ValueError("Public graph batch indices must be contiguous")
        return batch_size

    def forward_graph(self, graph: dict, *, target_sg: Tensor | None = None) -> dict:
        b = self._validate_graph(graph)
        enc = self.encode_graph(graph, b)
        sizes = torch.stack([
            torch.log(enc.formula_size),
            torch.log(enc.counts.float().clamp_min(1.0)),
        ], dim=-1)
        size = self.size(sizes)
        tokens = torch.cat([
            (self.cls + size)[:, None] + self.type_emb.weight[0],
            enc.mols + self.type_emb.weight[1],
        ], dim=1)
        pad = torch.cat([
            torch.zeros((b, 1), dtype=torch.bool, device=tokens.device), ~enc.mol_valid,
        ], dim=1)
        fused = self.norm(self.fusion(tokens, src_key_padding_mask=pad))
        h = fused[:, 0] + size
        comp_h = fused[:, 1:][enc.mol_batch, enc.slot] + enc.mol_tok
        hierarchy = {
            "system": self.head_system(h), "laue": self.head_laue(h),
            "bravais": self.head_bravais(h), "centro": self.head_centro(h),
        }
        sg_hier = self.head_sg(h)
        for i, (name, index) in enumerate((
            ("system", self.sg_to_system), ("laue", self.sg_to_laue),
            ("bravais", self.sg_to_bravais), ("centro", self.sg_to_centro),
        )):
            lp = F.log_softmax(hierarchy[name].float(), dim=-1).to(h.dtype)
            sg_hier = sg_hier + self.hier_weights[i].to(h.dtype) * lp.index_select(1, index)
        sg = torch.cat([sg_hier[:, :1] * 0.0 - 1.0e4, sg_hier[:, 1:]], dim=-1)
        log_vpa = self.head_vpa(h).squeeze(-1)
        log_cell_vol = log_vpa + torch.log(enc.formula_size) + math.log(4.0) + self.head_cell_vol(h).squeeze(-1)
        est_z = torch.exp(
            (log_cell_vol.float() - log_vpa.float() - torch.log(enc.formula_size.float())).clamp(-2.0, 5.0),
        ).clamp(0.5, 64.0)
        out = {
            **hierarchy, "sg": sg, "z_base": self.head_z(h), "h": h, "comp_h": comp_h,
            "mol_batch": enc.mol_batch, "stoich": enc.stoich,
            "log_vpa": log_vpa, "log_vpa_std": F.softplus(self.head_vpa_logstd(h).squeeze(-1)) + 0.02,
            "log_cell_vol": log_cell_vol, "est_z_from_vol": est_z,
            "formula_size": enc.formula_size,
        }
        out.update(self.wyckoff_logits_for_sg(
            out, target_sg if target_sg is not None else sg.argmax(dim=-1), enc.mol_batch,
        ))
        return out

    def forward(self, graph: dict, *, target_sg: Tensor | None = None) -> dict:
        return self.forward_graph(graph, target_sg=target_sg)


def load_chemistry_only_predictor(path: str, device: str = "cuda", *, state: dict | None = None):
    state = state if state is not None else torch.load(path, map_location="cpu", weights_only=False)
    if state.get("predictor_version") != NO_PXRD_PREDICTOR_VERSION:
        raise ValueError("Checkpoint is not a strict chemistry-only predictor")
    model = ChemistryOnlySymmetryPredictor(ChemistryOnlySymmetryConfig(**state["config"]))
    model.load_state_dict(state["ema"] if "ema" in state else state["model"], strict=True)
    return model.to(device).eval()
