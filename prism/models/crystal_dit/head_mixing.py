"""Full learned head mixing with a parallel split-K parameter-gradient reduction.

Forward retains the original einsum and cast order. The large reduction for
its small HxH adjoint is split into independent FP32 partial matrices on CUDA,
then reduced without atomics. Normalization and learned scales remain ordinary
PyTorch operations in PairBiasLayerModulation. No parameter/state layout changes.
"""
from __future__ import annotations

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable


def _reference(mixing: Tensor, bias: Tensor) -> Tensor:
    return torch.einsum("oh,bhij->boij", mixing.to(dtype=bias.dtype), bias)


def _torch_matrix_gradient(grad: Tensor, bias: Tensor, *, block: int = 512) -> Tensor:
    """CPU/float64 oracle: bounded matrix contractions with wide accumulation."""
    dtype = torch.float64 if grad.dtype == torch.float64 or bias.dtype == torch.float64 else torch.float32
    gradient, values = grad.flatten(2), bias.flatten(2)
    result = torch.zeros((grad.shape[1], bias.shape[1]), dtype=dtype, device=bias.device)
    for start in range(0, gradient.shape[-1], block):
        left = gradient[..., start:start + block].to(dtype)
        right = values[..., start:start + block].to(dtype)
        result = result + torch.bmm(left, right.transpose(1, 2)).sum(0)
    return result


class _SplitKHeadMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mixing: Tensor, bias: Tensor) -> Tensor:
 # Reproduce both casts: the original layer first casts the normalized
 # matrix to the bias dtype; einsum may then autocast both operands.
        matrix = mixing.to(dtype=bias.dtype)
        effective_dtype = bias.dtype
        if bias.dtype != torch.float64 and torch.is_autocast_enabled(bias.device.type):
            effective_dtype = torch.get_autocast_dtype(bias.device.type)
        matrix, values = matrix.to(effective_dtype), bias.to(effective_dtype)
        with torch.autocast(bias.device.type, enabled=False):
            output = torch.einsum("oh,bhij->boij", matrix, values)
        ctx.save_for_backward(matrix, values)
        ctx.mixing_dtype, ctx.bias_dtype = mixing.dtype, bias.dtype
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: Tensor):
        matrix, bias = ctx.saved_tensors
        grad = grad.to(matrix.dtype)
        with torch.autocast(grad.device.type, enabled=False):
            mixing_grad = bias_grad = None
            if ctx.needs_input_grad[0]:
                if grad.is_cuda and grad.dtype in (torch.float16, torch.bfloat16, torch.float32):
                    from .head_mixing_triton import matrix_gradient
                    mixing_grad = matrix_gradient(grad, bias)
                else:
                    mixing_grad = _torch_matrix_gradient(grad, bias)
 # The normalized matrix is FP32 in normal mixed-precision
 # training. Keep its accumulated adjoint FP32 through its norm.
                mixing_grad = mixing_grad.to(ctx.mixing_dtype)
            if ctx.needs_input_grad[1]:
                bias_grad = torch.einsum("oh,boij->bhij", matrix, grad).to(ctx.bias_dtype)
        return mixing_grad, bias_grad


def mix_pair_heads(mixing: Tensor, bias: Tensor, *, backend: str = "auto") -> Tensor:
    """Apply the same HxH head transform; override backend for paired profiling.

 auto keeps the original implementation for CPU/small tensors. split_k is
 explicitly testable on CPU, but only its CUDA path uses the tiled kernel.
 The custom backward supports first-order training gradients, not Hessians.
 """
    if backend not in {"auto", "reference", "split_k"}:
        raise ValueError("head mixing backend must be auto, reference or split_k")
    if (bias.ndim != 4 or mixing.ndim != 2 or mixing.shape != (bias.shape[1], bias.shape[1])
            or bias.shape[-1] != bias.shape[-2]):
        raise ValueError("head mixing expects mixing[H,H] and bias[B,H,L,L]")
    if mixing.device != bias.device or not mixing.is_floating_point() or not bias.is_floating_point():
        raise ValueError("head mixing operands must be floating tensors on the same device")
    reduction = bias.shape[0] * bias.shape[-2] * bias.shape[-1]
    supported = bias.dtype in (torch.float16, torch.bfloat16, torch.float32) and 1 <= bias.shape[1] <= 32
    use_split = backend == "split_k" or (backend == "auto" and bias.is_cuda and supported and reduction >= 65536)
    if not use_split:
        return _reference(mixing, bias)
    if bias.is_cuda and not supported:
        raise ValueError("CUDA split-K head mixing supports 1..32 heads and FP16/BF16/FP32")
    return _SplitKHeadMix.apply(mixing, bias)
