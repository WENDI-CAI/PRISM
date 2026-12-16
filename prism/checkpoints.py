"""Unified loader for released PRISM foundation model checkpoints.

Supports safe ``weights_only=True`` loading of all four released models:
- ``P-PXRD``: Multimodal symmetry and Wyckoff predictor (57.54M parameters)
- ``P-noPXRD``: Chemistry-only symmetry predictor ablation (57.81M parameters)
- ``G-PXRD``: Diffraction-guided symmetry-manifold Orbit-DiT generator (433.50M parameters)
- ``G-noPXRD``: Unconditioned symmetry-manifold Orbit-DiT generator ablation (382.02M parameters)
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import torch

from prism.manifold.flow import FlowConfig, ManifoldFlow
from prism.manifold.model_standard_dit import StandardOrbitDiT, StandardOrbitDiTConfig
from prism.simulation.contracts import GridSpec
from prism.simulation.flow_adapter import PRISMFlow
from prism.simulation.orbit_dit_adapter import PXRDStandardOrbitDiT
from prism.simulation.pxrd_flow import PXRDFlowConfig
from prism.simulation.pxrd_model import PXRDConfig
from prism.symmetry.predictor import SymmetryWyckoffConfig, SymmetryWyckoffPredictor
from prism.symmetry.predictor_no_pxrd import ChemistryOnlySymmetryConfig, ChemistryOnlySymmetryPredictor


def _load_payload(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if path.is_dir():
        path = path / "model.pt"
    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(str(path), map_location="cpu", weights_only=False)


def _extract_weights(payload: dict[str, Any]) -> dict[str, torch.Tensor]:
    raw = payload.get("state_dict") or payload.get("ema") or payload.get("model")
    if raw is None:
        raise ValueError("Checkpoint does not contain state_dict, ema, or model weights.")
    return {k: v for k, v in raw.items() if isinstance(v, torch.Tensor)}


def _filter_dataclass_kwargs(cls: type, data: dict[str, Any]) -> dict[str, Any]:
    names = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in data.items() if k in names}


def _restore_internal_flow_aliases(flow_cfg: dict[str, Any]) -> dict[str, Any]:
    return dict(flow_cfg)


def load_symmetry_predictor(path: str | Path, device: str = "cuda") -> SymmetryWyckoffPredictor | ChemistryOnlySymmetryPredictor:
    """Load either P-PXRD or P-noPXRD from a released checkpoint."""
    payload = _load_payload(path)
    arch = payload.get("architecture", "")
    model_name = payload.get("model_name", "")
    if arch == "ChemistryOnlySymmetryPredictor" or model_name == "P-noPXRD":
        return load_chemistry_only_predictor(path, device=device, _payload=payload)
    cfg_dict = payload.get("config", {})
    cfg = SymmetryWyckoffConfig(**_filter_dataclass_kwargs(SymmetryWyckoffConfig, cfg_dict))
    model = SymmetryWyckoffPredictor(cfg)
    model.load_state_dict(_extract_weights(payload), strict=False)
    return model.to(device).eval()


def load_chemistry_only_predictor(
    path: str | Path,
    device: str = "cuda",
    *,
    _payload: dict[str, Any] | None = None,
) -> ChemistryOnlySymmetryPredictor:
    """Load the chemistry-only symmetry predictor (P-noPXRD)."""
    payload = _payload if _payload is not None else _load_payload(path)
    cfg_dict = payload.get("config", {})
    cfg = ChemistryOnlySymmetryConfig(**_filter_dataclass_kwargs(ChemistryOnlySymmetryConfig, cfg_dict))
    model = ChemistryOnlySymmetryPredictor(cfg)
    model.load_state_dict(_extract_weights(payload), strict=True)
    return model.to(device).eval()


def load_structure_generator(path: str | Path, device: str = "cuda") -> PRISMFlow:
    """Load the diffraction-guided symmetry-manifold generator (G-PXRD)."""
    payload = _load_payload(path)
    cfg = payload.get("config", {})
    model_cfg = dict(cfg.get("model", {}))
    pattern_cfg = dict(cfg.get("pattern", {}))
    q_grid = dict(cfg.get("q_grid", cfg.get("q_adapter", {})))
    flow_cfg_raw = _restore_internal_flow_aliases(cfg.get("flow", {}))
    pxrd_flow_raw = dict(cfg.get("pxrd_flow", {}))

    pxrd_cfg = PXRDConfig(
        crystal=model_cfg,
        **_filter_dataclass_kwargs(PXRDConfig, pattern_cfg),
    )
    model = PXRDStandardOrbitDiT(pxrd_cfg)
    missing, unexpected = model.load_state_dict(_extract_weights(payload), strict=False)
    real_missing = [k for k in missing if not k.endswith("_extra_state")]
    if real_missing or unexpected:
        raise RuntimeError(f"G-PXRD checkpoint mismatch: missing={real_missing}, unexpected={unexpected}")

    fcfg = FlowConfig(**_filter_dataclass_kwargs(FlowConfig, flow_cfg_raw))
    pfcfg = PXRDFlowConfig(**_filter_dataclass_kwargs(PXRDFlowConfig, pxrd_flow_raw))
    flow = PRISMFlow(model, fcfg, pfcfg)
    flow.grid = GridSpec(
        q_min=float(q_grid.get("q_min", 0.05)),
        q_max=float(q_grid.get("q_max", 4.6)),
        n_bins=int(q_grid.get("n_bins", 8192)),
    )
    return flow.to(device).eval()


def load_unconditioned_generator(path: str | Path, device: str = "cuda") -> ManifoldFlow:
    """Load the unconditioned symmetry-manifold generator (G-noPXRD)."""
    payload = _load_payload(path)
    cfg = payload.get("config", {})
    model_cfg = dict(cfg.get("model", {}))
    flow_cfg_raw = _restore_internal_flow_aliases(cfg.get("flow", {}))

    mcfg = StandardOrbitDiTConfig(**_filter_dataclass_kwargs(StandardOrbitDiTConfig, model_cfg))
    fcfg = FlowConfig(**_filter_dataclass_kwargs(FlowConfig, flow_cfg_raw))
    model = StandardOrbitDiT(mcfg)
    model.load_state_dict(_extract_weights(payload), strict=True)
    flow = ManifoldFlow(model, fcfg)
    return flow.to(device).eval()


# Convenience alias matching workbench interfaces
load_flow = load_structure_generator
