"""Persistent FP32 gradient buckets for structure-weighted distributed updates.

All ranks finish their (possibly different number of) microbatches before any
collective. Fixed bucket order includes locally unused parameters as zeros, just
like the original reducer. This changes storage and communication scheduling,
not the global sum / structure-count objective or checkpoint representation.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

import torch
import torch.distributed as dist
from torch import nn


class PersistentGradientReducer:
    """Accumulate into bucket views, then asynchronously sum complete buckets.

 Call ``zero_grad`` before each update, and this object after all local
 backward calls. FP32 contiguous parameters need neither packing nor copying
 back. Other parameter layouts/dtypes retain native autograd accumulation and
 use an FP32 packing fallback, matching the preceding reducer's arithmetic.

 No autograd hooks or model/optimizer state are added. In particular, unused
 gradients become explicit zeros before the optimizer step, as they did in
 the structure-weighted trainer. Rebuild this object after checkpoint loading
 or changing parameter devices, shapes or trainability.
 """

    def __init__(self, parameters: Iterable[nn.Parameter], *,
                 bucket_numel: int = 16_000_000, process_group=None):
        if bucket_numel < 1:
            raise ValueError("bucket_numel must be positive")
        self.parameters = tuple(p for p in parameters if p.requires_grad)
        if len({id(p) for p in self.parameters}) != len(self.parameters):
            raise ValueError("gradient parameters must not be duplicated")
        if any(not p.is_floating_point() for p in self.parameters):
            raise TypeError("gradient parameters must be real floating tensors")
        self.process_group = process_group
        self.buffers: list[torch.Tensor] = []
        self._records: list[tuple[nn.Parameter, torch.Tensor, bool]] = []
        pending: list[nn.Parameter] = []
        elements = 0

        def flush():
            if not pending:
                return
            buffer = torch.empty(elements, dtype=torch.float32, device=pending[0].device)
            self.buffers.append(buffer)
            offset = 0
            for parameter in pending:
                view = buffer.narrow(0, offset, parameter.numel()).view_as(parameter)
                direct = parameter.dtype == torch.float32 and parameter.is_contiguous()
                self._records.append((parameter, view, direct))
                offset += parameter.numel()

        for parameter in self.parameters:
            if pending and (elements + parameter.numel() > bucket_numel
                            or parameter.device != pending[0].device):
                flush()
                pending, elements = [], 0
            pending.append(parameter)
            elements += parameter.numel()
        flush()

    @torch.no_grad()
    def zero_grad(self) -> None:
        if self.buffers:
            torch._foreach_zero_(self.buffers)
        for parameter, view, direct in self._records:
            parameter.grad = view if direct else None

    @torch.no_grad()
    def __call__(self, divisor: float | None = None) -> None:
        distributed = dist.is_available() and dist.is_initialized()
        if divisor is None:
            divisor = dist.get_world_size(self.process_group) if distributed else 1
        divisor = float(divisor)
        if not math.isfinite(divisor) or divisor <= 0:
            raise ValueError("gradient divisor must be finite and positive")

 # Also accept externally reset/replaced gradients (e.g. test harnesses).
 # The normal FP32 path keeps these exact views across every backward.
        for parameter, view, direct in self._records:
            gradient = parameter.grad
            if gradient is not view:
                if gradient is None:
                    view.zero_()
                elif gradient.is_sparse:
                    raise RuntimeError("sparse gradients are not supported")
                else:
                    view.copy_(gradient)
                if direct:
                    parameter.grad = view

        work = []
        if distributed:
            for buffer in self.buffers:
                work.append(dist.all_reduce(buffer, op=dist.ReduceOp.SUM,
                                            group=self.process_group, async_op=True))
 # NCCL wait establishes the dependency on the caller's CUDA stream;
 # Gloo wait waits for the CPU result. No bucket is consumed early.
        for handle in work:
            handle.wait()
        if self.buffers:
            torch._foreach_div_(self.buffers, divisor)
        for parameter, view, direct in self._records:
            if not direct:
                if parameter.grad is None:
                    parameter.grad = view.to(parameter.dtype).clone()
                else:
                    parameter.grad.copy_(view)
