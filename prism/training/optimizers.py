from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Sequence

import torch
import torch.nn as nn
from torch import Tensor


@dataclass(frozen=True)
class OptimizerParameterAudit:
    """Deterministic accounting for every trainable optimizer parameter."""

    muon_names: tuple[str, ...]
    adamw_names: tuple[str, ...]
    adamw_decay_names: tuple[str, ...]
    adamw_no_decay_names: tuple[str, ...]
    muon_numel: int
    adamw_numel: int
    muon_chunk_specs: Dict[str, tuple[int, ...]]
    exclusion_reason_counts: Dict[str, int]

    @property
    def trainable_numel(self) -> int:
        return self.muon_numel + self.adamw_numel

    @property
    def muon_fraction(self) -> float:
        if self.trainable_numel == 0:
            return 0.0
        return float(self.muon_numel) / float(self.trainable_numel)

    @property
    def chunked_muon_tensor_count(self) -> int:
        return len(self.muon_chunk_specs)

    @property
    def muon_orthogonalization_count(self) -> int:
        return sum(
            len(self.muon_chunk_specs.get(name, ())) or 1
            for name in self.muon_names
        )

    def summary(self) -> str:
        return (
            f"Muon: {len(self.muon_names)} tensors/{self.muon_numel:,} params; "
            f"CMuon: {self.chunked_muon_tensor_count} chunked tensors/"
            f"{self.muon_orthogonalization_count} orthogonalizations; "
            f"AdamW: {len(self.adamw_names)} tensors/{self.adamw_numel:,} params "
            f"({len(self.adamw_decay_names)} decay/"
            f"{len(self.adamw_no_decay_names)} no-decay tensors); "
            f"Muon fraction: {self.muon_fraction:.2%}; "
            f"exclusions: {dict(sorted(self.exclusion_reason_counts.items()))}"
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON/checkpoint-safe, deterministically ordered summary."""

        return {
            "muon_names": list(self.muon_names),
            "adamw_names": list(self.adamw_names),
            "adamw_decay_names": list(self.adamw_decay_names),
            "adamw_no_decay_names": list(self.adamw_no_decay_names),
            "muon_tensor_count": len(self.muon_names),
            "chunked_muon_tensor_count": self.chunked_muon_tensor_count,
            "muon_orthogonalization_count": self.muon_orthogonalization_count,
            "muon_chunk_specs": {
                name: list(self.muon_chunk_specs[name])
                for name in sorted(self.muon_chunk_specs)
            },
            "adamw_tensor_count": len(self.adamw_names),
            "muon_numel": int(self.muon_numel),
            "adamw_numel": int(self.adamw_numel),
            "trainable_numel": int(self.trainable_numel),
            "muon_fraction": float(self.muon_fraction),
            "exclusion_reason_counts": dict(
                sorted(self.exclusion_reason_counts.items())
            ),
        }


@dataclass(frozen=True)
class OptimizerParameterGroups:
    muon: tuple[nn.Parameter, ...]
    muon_chunk_sizes: tuple[tuple[int, ...] | None, ...]
    adamw: tuple[nn.Parameter, ...]
    adamw_no_decay: tuple[nn.Parameter, ...]
    audit: OptimizerParameterAudit


def _normalize_muon_chunk_sizes(
    raw_sizes: Any,
    parameter: nn.Parameter,
    *,
    name: str,
) -> tuple[int, ...] | None:
    if raw_sizes is None:
        return None
    try:
        sizes = tuple(int(size) for size in raw_sizes)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Muon chunk sizes for {name} must be an integer sequence"
        ) from exc
    if len(sizes) < 2 or any(size <= 0 for size in sizes):
        raise ValueError(
            f"Muon chunk sizes for {name} must contain at least two positive values"
        )
    if parameter.ndim != 2 or sum(sizes) != int(parameter.shape[0]):
        raise ValueError(
            f"Muon chunk sizes for {name} must partition matrix rows "
            f"{tuple(parameter.shape)}, got {sizes}"
        )
    return sizes


def _muon_exclusion_reason(
    name: str,
    parameter: nn.Parameter,
    *,
    registered: bool,
    min_dim: int,
    max_aspect_ratio: float,
) -> str | None:
    if parameter.ndim != 2:
        return "not_2d"
    if not name.endswith(".weight"):
        return "not_weight"
    if not registered:
        in_transformer_block = ".blocks." in f".{name}"
        if in_transformer_block and (".attn_mod." in name or ".ffn_mod." in name):
            return "adaln_conditioning"
        if "embedding" in name.lower():
            return "embedding"
        if "geometry" in name.lower() or "readout" in name.lower():
            return "geometry_or_output"
        return "outside_transformer_hidden"
    rows, cols = (int(parameter.shape[0]), int(parameter.shape[1]))
    if min(rows, cols) < int(min_dim):
        return "below_min_dim"
    aspect_ratio = float(max(rows, cols)) / float(max(1, min(rows, cols)))
    if aspect_ratio > float(max_aspect_ratio):
        return "aspect_ratio"
    return None


def partition_optimizer_parameters(
    module: nn.Module,
    *,
    min_dim: int = 128,
    max_aspect_ratio: float = 8.0,
) -> OptimizerParameterGroups:
    """Partition trainable parameters into disjoint Muon and AdamW groups.

 Name matching is prefix agnostic, so the result is unchanged when the
 module is nested under Lightning or a DistributedDataParallel wrapper.
 """

 # Scalars/vectors cover the project's custom RMSNorm and learned gates.
 # Module identity also protects multidimensional built-in norm weights.
    norm_types = (
        nn.LayerNorm,
        nn.GroupNorm,
        nn.modules.batchnorm._BatchNorm,
        nn.modules.instancenorm._InstanceNorm,
    )
    if hasattr(nn, "RMSNorm"):
        norm_types += (nn.RMSNorm,)
    norm_ids = {
        id(parameter)
        for submodule in module.modules()
        if isinstance(submodule, norm_types)
        for parameter in submodule.parameters(recurse=False)
    }
    registered_ids: set[int] = set()
    registered_chunk_sizes: dict[int, tuple[int, ...]] = {}
    for module_name, submodule in module.named_modules():
        if not bool(getattr(submodule, "_sala_muon", False)):
            continue
        for local_name, parameter in submodule.named_parameters(recurse=False):
 # The tag opts in the matrix, not the entire Linear module.
 # JiT projections retain biases, which belong to AdamW.
            if local_name != "weight":
                continue
            parameter_id = id(parameter)
            registered_ids.add(parameter_id)
            chunk_sizes = _normalize_muon_chunk_sizes(
                getattr(submodule, "_sala_muon_chunk_sizes", None),
                parameter,
                name=f"{module_name}.{local_name}".lstrip("."),
            )
            if chunk_sizes is not None:
                registered_chunk_sizes[parameter_id] = chunk_sizes

    muon_parameters: list[nn.Parameter] = []
    muon_chunk_sizes: list[tuple[int, ...] | None] = []
    adamw_parameters: list[nn.Parameter] = []
    adamw_no_decay: list[nn.Parameter] = []
    muon_names: list[str] = []
    muon_chunk_specs: dict[str, tuple[int, ...]] = {}
    adamw_names: list[str] = []
    adamw_decay_names: list[str] = []
    adamw_no_decay_names: list[str] = []
    exclusion_reasons: Counter[str] = Counter()
    seen: set[int] = set()

    for name, parameter in module.named_parameters():
        if not parameter.requires_grad:
            continue
        parameter_id = id(parameter)
        if parameter_id in seen:
            raise ValueError(
                f"Trainable parameter is registered more than once: {name}"
            )
        seen.add(parameter_id)
        reason = _muon_exclusion_reason(
            name,
            parameter,
            registered=(
                parameter_id in registered_ids and parameter_id not in norm_ids
            ),
            min_dim=min_dim,
            max_aspect_ratio=max_aspect_ratio,
        )
        if reason is None:
            chunk_sizes = registered_chunk_sizes.get(parameter_id)
            if chunk_sizes is not None:
                cols = int(parameter.shape[1])
                for chunk_rows in chunk_sizes:
                    if min(chunk_rows, cols) < int(min_dim):
                        raise ValueError(
                            f"Muon chunk for {name} falls below min_dim={min_dim}: "
                            f"{chunk_rows}x{cols}"
                        )
                    aspect_ratio = float(max(chunk_rows, cols)) / float(
                        max(1, min(chunk_rows, cols))
                    )
                    if aspect_ratio > float(max_aspect_ratio):
                        raise ValueError(
                            f"Muon chunk for {name} exceeds max_aspect_ratio="
                            f"{max_aspect_ratio}: {chunk_rows}x{cols}"
                        )
            muon_parameters.append(parameter)
            muon_chunk_sizes.append(chunk_sizes)
            muon_names.append(name)
            if chunk_sizes is not None:
                muon_chunk_specs[name] = chunk_sizes
        else:
            adamw_parameters.append(parameter)
            adamw_names.append(name)
            if (
                parameter.ndim < 2
                or name.rsplit(".", 1)[-1] == "bias"
                or parameter_id in norm_ids
            ):
                adamw_no_decay.append(parameter)
                adamw_no_decay_names.append(name)
            else:
                adamw_decay_names.append(name)
            exclusion_reasons[reason] += 1

    if not muon_parameters:
        raise ValueError(
            "hybrid_muon selected no eligible Transformer matrices; expected "
            "explicitly Muon-tagged attention/FFN weights satisfying "
            f"min_dim={min_dim} and max_aspect_ratio={max_aspect_ratio}"
        )
    if len(seen) != len(muon_parameters) + len(adamw_parameters):
        raise RuntimeError("Optimizer parameter partition is not exhaustive")

    audit = OptimizerParameterAudit(
        muon_names=tuple(muon_names),
        adamw_names=tuple(adamw_names),
        adamw_decay_names=tuple(adamw_decay_names),
        adamw_no_decay_names=tuple(adamw_no_decay_names),
        muon_numel=sum(parameter.numel() for parameter in muon_parameters),
        adamw_numel=sum(parameter.numel() for parameter in adamw_parameters),
        muon_chunk_specs=muon_chunk_specs,
        exclusion_reason_counts=dict(exclusion_reasons),
    )
    return OptimizerParameterGroups(
        muon=tuple(muon_parameters),
        muon_chunk_sizes=tuple(muon_chunk_sizes),
        adamw=tuple(adamw_parameters),
        adamw_no_decay=tuple(adamw_no_decay),
        audit=audit,
    )


def newton_schulz_orthogonalize(matrix: Tensor, *, steps: int = 5) -> Tensor:
    """Approximate the polar factor of a two-dimensional update matrix.

 The quintic iteration is the one used by the reference Muon optimizer. It
 deliberately runs in float32 (or float64 for double inputs), independent of
 autocast, and forms the Gram matrix along the smaller matrix dimension.
 """

    if matrix.ndim != 2:
        raise ValueError(f"Muon requires a 2D update matrix, got shape {matrix.shape}")
    if int(steps) < 1:
        raise ValueError("Newton-Schulz steps must be positive")
    with torch.autocast(device_type=matrix.device.type, enabled=False):
        compute_dtype = torch.float64 if matrix.dtype == torch.float64 else torch.float32
        x = matrix.to(dtype=compute_dtype)
        transposed = x.shape[0] > x.shape[1]
        if transposed:
            x = x.transpose(0, 1)
        eps = torch.finfo(compute_dtype).eps
        x = x / x.norm().clamp_min(eps)

 # Coefficients for a stable quintic iteration whose slope at zero is > 1.
        a, b, c = 3.4445, -4.7750, 2.0315
        for _ in range(int(steps)):
            gram = x @ x.transpose(0, 1)
            x = a * x + (b * gram + c * (gram @ gram)) @ x
        if transposed:
            x = x.transpose(0, 1)
        return x


class HybridMuon(torch.optim.Optimizer):
    """CMuon for Transformer matrices and AdamW for remaining parameters.

 This implementation has no process-global state or collectives. Under DDP
 every rank applies the same deterministic update to already-synchronized
 gradients, just like a conventional AdamW optimizer. Functionally
 distinct row blocks of fused matrices are orthogonalized and RMS-scaled
 independently before their updates are concatenated.
 """

    def __init__(
        self,
        *,
        muon_parameters: Iterable[nn.Parameter],
        muon_chunk_sizes: Iterable[Sequence[int] | None] | None = None,
        adamw_parameters: Iterable[nn.Parameter],
        muon_lr: float,
        adamw_lr: float,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        muon_weight_decay: float = 0.0,
        adamw_weight_decay: float = 0.0,
        adamw_betas: Sequence[float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
        adjust_lr_fn: str = "match_rms_adamw",
        adamw_no_decay_parameters: Iterable[nn.Parameter] | None = None,
        foreach: bool = False,
    ) -> None:
        muon_parameters = list(muon_parameters)
        adamw_parameters = list(adamw_parameters)
        all_parameters = muon_parameters + adamw_parameters
        if len({id(parameter) for parameter in all_parameters}) != len(all_parameters):
            raise ValueError(
                "HybridMuon parameter groups must be disjoint and duplicate-free"
            )
        no_decay_parameters = (
            list(adamw_no_decay_parameters)
            if adamw_no_decay_parameters is not None
            else []
        )
        no_decay_ids = {id(parameter) for parameter in no_decay_parameters}
        if len(no_decay_ids) != len(no_decay_parameters):
            raise ValueError("AdamW no-decay parameters contain duplicates")
        adamw_ids = {id(parameter) for parameter in adamw_parameters}
        if not no_decay_ids.issubset(adamw_ids):
            raise ValueError("AdamW no-decay parameters must be an AdamW subset")
        if muon_chunk_sizes is None:
            resolved_chunk_sizes: list[tuple[int, ...] | None] = [
                None for _ in muon_parameters
            ]
        else:
            raw_chunk_sizes = list(muon_chunk_sizes)
            if len(raw_chunk_sizes) != len(muon_parameters):
                raise ValueError(
                    "Muon chunk metadata must align one-to-one with Muon parameters"
                )
            resolved_chunk_sizes = [
                _normalize_muon_chunk_sizes(
                    sizes,
                    parameter,
                    name=f"muon_parameters[{index}]",
                )
                for index, (parameter, sizes) in enumerate(
                    zip(muon_parameters, raw_chunk_sizes)
                )
            ]
        if not muon_parameters:
            raise ValueError("HybridMuon requires at least one Muon parameter")
        if float(muon_lr) <= 0.0 or float(adamw_lr) <= 0.0:
            raise ValueError("Optimizer learning rates must be positive")
        if not 0.0 <= float(momentum) < 1.0:
            raise ValueError("Muon momentum must be in [0, 1)")
        if int(ns_steps) < 1:
            raise ValueError("Muon Newton-Schulz steps must be positive")
        if float(muon_weight_decay) < 0.0 or float(adamw_weight_decay) < 0.0:
            raise ValueError("Optimizer weight decay must be non-negative")
        if len(adamw_betas) != 2:
            raise ValueError("adamw_betas must contain exactly two values")
        beta1, beta2 = float(adamw_betas[0]), float(adamw_betas[1])
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError("AdamW betas must be in [0, 1)")
        if float(adamw_eps) <= 0.0:
            raise ValueError("AdamW epsilon must be positive")
        adjust_lr_fn = str(adjust_lr_fn).strip().lower()
        if adjust_lr_fn not in {"original", "match_rms_adamw"}:
            raise ValueError(
                "Muon adjust_lr_fn must be original or match_rms_adamw"
            )
        for parameter in muon_parameters:
            if parameter.ndim != 2:
                raise ValueError(
                    f"Muon parameter must be 2D, got shape {tuple(parameter.shape)}"
                )

 # Execution choice stays outside parameter groups so legacy
 # state_dict layouts and per-parameter optimizer states stay unchanged.
        self.foreach = bool(foreach)

        self._muon_chunk_sizes = {
            id(parameter): chunk_sizes
            for parameter, chunk_sizes in zip(
                muon_parameters, resolved_chunk_sizes
            )
            if chunk_sizes is not None
        }

        parameter_groups: list[Dict[str, Any]] = [
            {
                "params": muon_parameters,
                "algorithm": "muon",
                "lr": float(muon_lr),
                "weight_decay": float(muon_weight_decay),
                "momentum": float(momentum),
                "nesterov": bool(nesterov),
                "ns_steps": int(ns_steps),
                "adjust_lr_fn": adjust_lr_fn,
            }
        ]
 # Preserve the historical two-group layout and parameter order at
 # zero decay, so legacy zero-decay optimizer checkpoints still load.
 # Nonzero-decay recipes split matrices from biases/norms and should
 # start in a new run directory when replacing an old unsplit recipe.
        adamw_groups = [(adamw_parameters, float(adamw_weight_decay))]
        if float(adamw_weight_decay) > 0.0 and no_decay_ids:
            adamw_groups = [
                (
                    [p for p in adamw_parameters if id(p) not in no_decay_ids],
                    float(adamw_weight_decay),
                ),
                ([p for p in adamw_parameters if id(p) in no_decay_ids], 0.0),
            ]
        for parameters, weight_decay in adamw_groups:
            if parameters:
                parameter_groups.append(
                    {
                        "params": parameters,
                        "algorithm": "adamw",
                        "lr": float(adamw_lr),
                        "weight_decay": weight_decay,
                        "betas": (beta1, beta2),
                        "eps": float(adamw_eps),
                    }
                )
        super().__init__(parameter_groups, defaults={})

    @staticmethod
    def _compute_dtype(tensor: Tensor) -> torch.dtype:
        return torch.float64 if tensor.dtype == torch.float64 else torch.float32

    @staticmethod
    def _muon_update_scale(
        rows: int,
        cols: int,
        *,
        adjust_lr_fn: str,
    ) -> float:
        if adjust_lr_fn == "match_rms_adamw":
            return 0.2 * math.sqrt(float(max(rows, cols)))
        return math.sqrt(max(1.0, float(rows) / float(max(cols, 1))))

    def _orthogonalized_muon_update(
        self,
        parameter: nn.Parameter,
        update: Tensor,
        group: Mapping[str, Any],
    ) -> Tensor:
        chunk_sizes = self._muon_chunk_sizes.get(id(parameter))
        chunks = (
            torch.split(update, chunk_sizes, dim=0)
            if chunk_sizes is not None
            else (update,)
        )
        adjust_lr_fn = str(group.get("adjust_lr_fn", "match_rms_adamw"))
        scaled_chunks: list[Tensor] = []
        for chunk in chunks:
            orthogonalized = newton_schulz_orthogonalize(
                chunk,
                steps=int(group["ns_steps"]),
            )
            scale = self._muon_update_scale(
                int(chunk.shape[0]),
                int(chunk.shape[1]),
                adjust_lr_fn=adjust_lr_fn,
            )
            scaled_chunks.append(orthogonalized * scale)
        return (
            scaled_chunks[0]
            if len(scaled_chunks) == 1
            else torch.cat(scaled_chunks, dim=0)
        )

    def _step_muon(self, parameter: nn.Parameter, group: Mapping[str, Any]) -> None:
        gradient = parameter.grad
        if gradient is None:
            return
        if gradient.is_sparse:
            raise RuntimeError("HybridMuon does not support sparse gradients")
        compute_dtype = self._compute_dtype(gradient)
        grad = gradient.detach().to(dtype=compute_dtype)
        state = self.state[parameter]
        momentum_buffer = state.get("momentum_buffer")
        if momentum_buffer is None:
            momentum_buffer = torch.zeros_like(grad)
        elif momentum_buffer.dtype != compute_dtype:
            momentum_buffer = momentum_buffer.to(dtype=compute_dtype)
        momentum = float(group["momentum"])
        momentum_buffer.lerp_(grad, 1.0 - momentum)
        state["momentum_buffer"] = momentum_buffer
        state["step"] = int(state.get("step", 0)) + 1
        update = (
            grad.lerp(momentum_buffer, momentum)
            if bool(group["nesterov"])
            else momentum_buffer
        )
        update = self._orthogonalized_muon_update(parameter, update, group)
        learning_rate = float(group["lr"]) * float(getattr(parameter, "_sala_lr_scale", 1.0))
        weight_decay = float(group["weight_decay"]) * float(getattr(parameter, "_sala_wd_scale", 1.0))
        if weight_decay:
            parameter.mul_(1.0 - learning_rate * weight_decay)
        parameter.add_(
            update.to(device=parameter.device, dtype=parameter.dtype),
            alpha=-learning_rate,
        )

    def _step_adamw(self, parameter: nn.Parameter, group: Mapping[str, Any]) -> None:
        gradient = parameter.grad
        if gradient is None:
            return
        if gradient.is_sparse:
            raise RuntimeError(
                "HybridMuon AdamW branch does not support sparse gradients"
            )
        compute_dtype = self._compute_dtype(gradient)
        grad = gradient.detach().to(dtype=compute_dtype)
        state = self.state[parameter]
        exp_avg = state.get("exp_avg")
        exp_avg_sq = state.get("exp_avg_sq")
        if exp_avg is None:
            exp_avg = torch.zeros_like(grad)
            exp_avg_sq = torch.zeros_like(grad)
        else:
            exp_avg = exp_avg.to(dtype=compute_dtype)
            exp_avg_sq = exp_avg_sq.to(dtype=compute_dtype)
        step = int(state.get("step", 0)) + 1
        beta1, beta2 = group["betas"]
        exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
        state["step"] = step
        state["exp_avg"] = exp_avg
        state["exp_avg_sq"] = exp_avg_sq

        learning_rate = float(group["lr"]) * float(getattr(parameter, "_sala_lr_scale", 1.0))
        weight_decay = float(group["weight_decay"]) * float(getattr(parameter, "_sala_wd_scale", 1.0))
        if weight_decay:
            parameter.mul_(1.0 - learning_rate * weight_decay)
        bias_correction1 = 1.0 - beta1**step
        bias_correction2 = 1.0 - beta2**step
        denominator = exp_avg_sq.sqrt().div_(math.sqrt(bias_correction2))
        denominator.add_(float(group["eps"]))
        update = exp_avg.div(denominator).mul_(-learning_rate / bias_correction1)
        parameter.add_(update.to(device=parameter.device, dtype=parameter.dtype))

    def _step_adamw_foreach(self, group: Mapping[str, Any]) -> None:
        """Fuse pointwise launches without changing AdamW operation ordering."""
        buckets: dict[tuple, list[tuple[Tensor, Tensor, Tensor, Tensor]]] = {}
        for parameter in group["params"]:
            gradient = parameter.grad
            if gradient is None:
                continue
            if gradient.is_sparse:
                raise RuntimeError(
                    "HybridMuon AdamW branch does not support sparse gradients"
                )
            dtype = self._compute_dtype(gradient)
            grad = gradient.detach().to(dtype=dtype)
            state = self.state[parameter]
            exp_avg = state.get("exp_avg")
            if exp_avg is None:
                exp_avg = torch.zeros_like(grad)
                exp_avg_sq = torch.zeros_like(grad)
            else:
                exp_avg = exp_avg.to(dtype=dtype)
                exp_avg_sq = state["exp_avg_sq"].to(dtype=dtype)
            step = int(state.get("step", 0)) + 1
            state.update(step=step, exp_avg=exp_avg, exp_avg_sq=exp_avg_sq)
 # Missing gradients may give tensors different step counters.
 # Bias corrections therefore belong to a step-specific bucket.
            key = (parameter.device, dtype, parameter.dtype, step)
            buckets.setdefault(key, []).append((parameter, grad, exp_avg, exp_avg_sq))

        beta1, beta2 = group["betas"]
        learning_rate = float(group["lr"])
        decay = float(group["weight_decay"])
        for (*_, step), records in buckets.items():
            parameters, gradients, averages, squares = map(list, zip(*records))
            torch._foreach_mul_(averages, beta1)
            torch._foreach_add_(averages, gradients, alpha=1.0 - beta1)
            torch._foreach_mul_(squares, beta2)
            torch._foreach_addcmul_(squares, gradients, gradients, value=1.0 - beta2)
            if decay:
                std_params = [
                    p for p in parameters
                    if float(getattr(p, "_sala_lr_scale", 1.0)) == 1.0
                    and float(getattr(p, "_sala_wd_scale", 1.0)) == 1.0
                ]
                if std_params:
                    torch._foreach_mul_(std_params, 1.0 - learning_rate * decay)
                for p in parameters:
                    s_lr = float(getattr(p, "_sala_lr_scale", 1.0))
                    s_wd = float(getattr(p, "_sala_wd_scale", 1.0))
                    if s_lr != 1.0 or s_wd != 1.0:
                        p.mul_(1.0 - learning_rate * s_lr * decay * s_wd)
            bias_correction1 = 1.0 - beta1**step
            bias_correction2 = 1.0 - beta2**step
            denominators = torch._foreach_sqrt(squares)
            torch._foreach_div_(denominators, math.sqrt(bias_correction2))
            torch._foreach_add_(denominators, float(group["eps"]))
            updates = torch._foreach_div(averages, denominators)
            torch._foreach_mul_(updates, -learning_rate / bias_correction1)
            scaled_updates = []
            for parameter, update in zip(parameters, updates):
                s_lr = float(getattr(parameter, "_sala_lr_scale", 1.0))
                if s_lr != 1.0:
                    update = update * s_lr
                scaled_updates.append(update.to(device=parameter.device, dtype=parameter.dtype))
            torch._foreach_add_(parameters, scaled_updates)

    @staticmethod
    def _batched_newton_schulz(stack: Tensor, *, steps: int = 5) -> Tensor:
        with torch.autocast(device_type=stack.device.type, enabled=False):
            compute_dtype = torch.float64 if stack.dtype == torch.float64 else torch.float32
            x = stack.to(dtype=compute_dtype)
            transposed = x.shape[-2] > x.shape[-1]
            if transposed:
                x = x.transpose(-2, -1)
            eps = torch.finfo(compute_dtype).eps
            norms = x.flatten(1).norm(dim=1).view(-1, 1, 1).clamp_min(eps)
            x = x / norms
            a, b, c = 3.4445, -4.7750, 2.0315
            for _ in range(int(steps)):
                gram = torch.bmm(x, x.transpose(-2, -1))
                x = a * x + torch.bmm(b * gram + c * torch.bmm(gram, gram), x)
            if transposed:
                x = x.transpose(-2, -1)
            return x

    def _step_muon_foreach(self, group: Mapping[str, Any]) -> None:
        active_params: list[nn.Parameter] = []
        grads: list[Tensor] = []
        bufs: list[Tensor] = []
        for parameter in group["params"]:
            gradient = parameter.grad
            if gradient is None:
                continue
            if gradient.is_sparse:
                raise RuntimeError("HybridMuon does not support sparse gradients")
            if not parameter.is_cuda:
                self._step_muon(parameter, group)
                continue
            compute_dtype = self._compute_dtype(gradient)
            grad = gradient.detach().to(dtype=compute_dtype)
            state = self.state[parameter]
            momentum_buffer = state.get("momentum_buffer")
            if momentum_buffer is None:
                momentum_buffer = torch.zeros_like(grad)
            elif momentum_buffer.dtype != compute_dtype:
                momentum_buffer = momentum_buffer.to(dtype=compute_dtype)
            state["momentum_buffer"] = momentum_buffer
            state["step"] = int(state.get("step", 0)) + 1
            active_params.append(parameter)
            grads.append(grad)
            bufs.append(momentum_buffer)

        if not active_params:
            return

        momentum = float(group["momentum"])
        torch._foreach_lerp_(bufs, grads, 1.0 - momentum)
        raw_updates = (
            torch._foreach_lerp(grads, bufs, momentum)
            if bool(group["nesterov"])
            else bufs
        )

        ns_steps = int(group["ns_steps"])
        adjust_lr_fn = str(group.get("adjust_lr_fn", "match_rms_adamw"))
        shape_groups: dict[tuple[torch.device, torch.dtype, int, int], list[tuple[int, int, Tensor]]] = {}
        param_chunks: list[list[Tensor | None]] = []

        for p_idx, (parameter, u_mat) in enumerate(zip(active_params, raw_updates)):
            chunk_sizes = self._muon_chunk_sizes.get(id(parameter))
            chunks = (
                torch.split(u_mat, chunk_sizes, dim=0)
                if chunk_sizes is not None
                else (u_mat,)
            )
            param_chunks.append([None] * len(chunks))
            for c_idx, chunk in enumerate(chunks):
                key = (chunk.device, chunk.dtype, int(chunk.shape[0]), int(chunk.shape[1]))
                shape_groups.setdefault(key, []).append((p_idx, c_idx, chunk))

        for (dev, dt, rows, cols), items in shape_groups.items():
            scale = self._muon_update_scale(rows, cols, adjust_lr_fn=adjust_lr_fn)
            if len(items) == 1:
                p_idx, c_idx, chunk = items[0]
                orth = newton_schulz_orthogonalize(chunk, steps=ns_steps) * scale
                param_chunks[p_idx][c_idx] = orth
            else:
                stacked = torch.stack([it[2] for it in items], dim=0)
                orth_batch = self._batched_newton_schulz(stacked, steps=ns_steps) * scale
                for (p_idx, c_idx, _), orth in zip(items, orth_batch.unbind(0)):
                    param_chunks[p_idx][c_idx] = orth

        final_updates = []
        for p, chunks in zip(active_params, param_chunks):
            u = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
            s_lr = float(getattr(p, "_sala_lr_scale", 1.0))
            if s_lr != 1.0:
                u = u * s_lr
            final_updates.append(u.to(device=p.device, dtype=p.dtype))

        learning_rate = float(group["lr"])
        weight_decay = float(group["weight_decay"])
        if weight_decay:
            std_params = [
                p for p in active_params
                if float(getattr(p, "_sala_lr_scale", 1.0)) == 1.0
                and float(getattr(p, "_sala_wd_scale", 1.0)) == 1.0
            ]
            if std_params:
                torch._foreach_mul_(std_params, 1.0 - learning_rate * weight_decay)
            for p in active_params:
                s_lr = float(getattr(p, "_sala_lr_scale", 1.0))
                s_wd = float(getattr(p, "_sala_wd_scale", 1.0))
                if s_lr != 1.0 or s_wd != 1.0:
                    p.mul_(1.0 - learning_rate * s_lr * weight_decay * s_wd)
        torch._foreach_add_(active_params, final_updates, alpha=-learning_rate)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            algorithm = group.get("algorithm")
            if algorithm not in {"muon", "adamw"}:
                raise RuntimeError(
                    f"Unknown HybridMuon parameter algorithm: {algorithm}"
                )
            if algorithm == "adamw" and self.foreach:
                self._step_adamw_foreach(group)
            elif algorithm == "muon" and self.foreach:
                self._step_muon_foreach(group)
            else:
                for parameter in group["params"]:
                    if algorithm == "muon":
                        self._step_muon(parameter, group)
                    else:
                        self._step_adamw(parameter, group)
        return loss


def build_hybrid_muon_optimizer(
    module: nn.Module,
    *,
    adamw_lr: float,
    adamw_weight_decay: float,
    config: Mapping[str, Any],
) -> tuple[HybridMuon, OptimizerParameterAudit]:
    groups = partition_optimizer_parameters(
        module,
        min_dim=int(config["min_dim"]),
        max_aspect_ratio=float(config["max_aspect_ratio"]),
    )
    optimizer = HybridMuon(
        muon_parameters=groups.muon,
        muon_chunk_sizes=groups.muon_chunk_sizes,
        adamw_parameters=groups.adamw,
        adamw_no_decay_parameters=groups.adamw_no_decay,
        muon_lr=float(config["lr"]),
        adamw_lr=float(adamw_lr),
        momentum=float(config["momentum"]),
        nesterov=bool(config["nesterov"]),
        ns_steps=int(config["ns_steps"]),
        muon_weight_decay=float(config["weight_decay"]),
        adamw_weight_decay=float(adamw_weight_decay),
        adamw_betas=config["adamw_betas"],
        adamw_eps=float(config["adamw_eps"]),
        adjust_lr_fn=str(config.get("adjust_lr_fn", "match_rms_adamw")),
        foreach=bool(config.get("foreach", False)),
    )
    return optimizer, groups.audit


__all__ = [
    "HybridMuon",
    "OptimizerParameterAudit",
    "OptimizerParameterGroups",
    "build_hybrid_muon_optimizer",
    "newton_schulz_orthogonalize",
    "partition_optimizer_parameters",
]
