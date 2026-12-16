"""Tiled FP32 adjoint for a small head matrix with millions of reduction terms."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["TOTAL"])
def _matrix_partial(X, GRAD, PARTIAL, TOTAL,
                    HEADS: tl.constexpr, LENGTH: tl.constexpr,
                    X0: tl.constexpr, X1: tl.constexpr, X2: tl.constexpr, X3: tl.constexpr,
                    G0: tl.constexpr, G1: tl.constexpr, G2: tl.constexpr, G3: tl.constexpr,
                    HEAD_BLOCK: tl.constexpr, K_BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    k = tile.to(tl.int64) * K_BLOCK + tl.arange(0, K_BLOCK)
    h = tl.arange(0, HEAD_BLOCK)
    graph = k // (LENGTH * LENGTH)
    row = (k // LENGTH) % LENGTH
    column = k % LENGTH
    xp = graph * X0 + row * X2 + column * X3
    gp = graph * G0 + row * G2 + column * G3
    valid = (h[:, None] < HEADS) & (k[None, :] < TOTAL)
    left = tl.load(GRAD + h[:, None] * G1 + gp[None, :], valid, other=0)
    right = tl.load(X + h[:, None] * X1 + xp[None, :], valid, other=0)
 # BF16/FP16 use Tensor Cores with FP32 accumulation; FP32 explicitly avoids
 # TF32 truncation. Each program owns one partial, so there are no atomics.
    value = tl.dot(left, tl.trans(right), input_precision="ieee", out_dtype=tl.float32)
    offsets = tile.to(tl.int64) * HEAD_BLOCK * HEAD_BLOCK + h[:, None] * HEAD_BLOCK + h[None, :]
    tl.store(PARTIAL + offsets, value)


def matrix_gradient(grad: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    heads, length = bias.shape[1], bias.shape[-1]
    total = bias.shape[0] * length * length
    if not total:
        return torch.zeros((heads, heads), device=bias.device, dtype=torch.float32)
    head_block, block = max(16, triton.next_power_of_2(heads)), 512
    tiles = triton.cdiv(total, block)
    partial = torch.empty((tiles, head_block, head_block), device=bias.device, dtype=torch.float32)
    _matrix_partial[(tiles,)](
        bias, grad, partial, total, HEADS=heads, LENGTH=length,
        X0=bias.stride(0), X1=bias.stride(1), X2=bias.stride(2), X3=bias.stride(3),
        G0=grad.stride(0), G1=grad.stride(1), G2=grad.stride(2), G3=grad.stride(3),
        HEAD_BLOCK=head_block, K_BLOCK=block, num_warps=4, num_stages=2,
    )
    return partial.sum(0)[:heads, :heads].contiguous()
