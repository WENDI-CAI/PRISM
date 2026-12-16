"""Dense bias packing with a reused grouped layout and FP32 gradient sums.

Head mixing remains in PyTorch. These kernels implement only lookup/replacement,
whose backward is a segmented sum for static rows and a gather for unique edges.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

_TILE = 512


@dataclass(frozen=True)
class PackedBiasLayout:
    codes: torch.Tensor
    owners: torch.Tensor
    permutation: torch.Tensor
    boundaries: torch.Tensor
    tile_offsets: torch.Tensor
    indices: torch.Tensor
    rows: int
    tiles: int


def prepare_layout(codes, indices, table_rows):
    """Sort static pair codes once; all attention layers reuse this layout."""
    codes = codes.contiguous()
    flat = codes.reshape(-1)
    owners = torch.full_like(flat, -1)
    owners.index_copy_(0, indices, torch.arange(
        indices.numel(), device=codes.device, dtype=owners.dtype,
    ))
    keys = flat.clone()
    keys.index_fill_(0, indices, table_rows)
    sorted_keys, permutation = keys.sort()
    boundaries = torch.searchsorted(sorted_keys, torch.arange(
        table_rows + 1, device=codes.device, dtype=keys.dtype,
    ))
    counts = boundaries[1:] - boundaries[:-1]
    tile_counts = torch.div(counts + _TILE - 1, _TILE, rounding_mode="floor")
    tile_offsets = torch.cat([counts.new_zeros(1), tile_counts.cumsum(0)])
 # ceil(sum(n_i)/tile) + rows bounds sum(ceil(n_i/tile)); no GPU sync.
    tiles = triton.cdiv(flat.numel(), _TILE) + table_rows
    return PackedBiasLayout(
        codes, owners, permutation, boundaries, tile_offsets, indices,
        table_rows, tiles,
    )


# Batch size and stochastic edge count must not create new compiled kernels.
# PAIRS/LENGTH remain specialized to the finite aligned token-length buckets.
@triton.jit(do_not_specialize=["TOTAL"])
def _pack(TABLE, OVERRIDE, CODE, OWNER, OUT,
          PAIRS: tl.constexpr, HEADS: tl.constexpr, TOTAL,
          BLOCK: tl.constexpr):
    out = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = out < TOTAL
    graph = out // (HEADS * PAIRS)
    head = (out // PAIRS) % HEADS
    pair = out % PAIRS
    source = graph * PAIRS + pair
    code = tl.load(CODE + source, valid, other=0)
    owner = tl.load(OWNER + source, valid, other=-1).to(tl.int64)
    base = tl.load(TABLE + code * HEADS + head, valid & (owner < 0), other=0)
    edge = tl.load(OVERRIDE + owner * HEADS + head, valid & (owner >= 0), other=0)
    tl.store(OUT + out, tl.where(owner >= 0, edge, base), valid)


@triton.jit(do_not_specialize=["COUNT"])
def _override_grad(GRAD, INDICES, OUT,
                   LENGTH: tl.constexpr, HEADS: tl.constexpr, COUNT,
                   S0: tl.constexpr, S1: tl.constexpr,
                   S2: tl.constexpr, S3: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = row < COUNT
    edge, head = row // HEADS, row % HEADS
    pair = tl.load(INDICES + edge, valid, other=0)
    graph = pair // (LENGTH * LENGTH)
    source = (pair // LENGTH) % LENGTH
    destination = pair % LENGTH
    value = tl.load(GRAD + graph * S0 + head * S1 + source * S2 + destination * S3,
                    valid, other=0)
    tl.store(OUT + row, value, valid)


@triton.jit
def _static_partial(GRAD, PERMUTATION, BOUNDARIES, TILE_OFFSETS, PARTIAL,
                    LENGTH: tl.constexpr, HEADS: tl.constexpr, ROWS: tl.constexpr,
                    S0: tl.constexpr, S1: tl.constexpr,
                    S2: tl.constexpr, S3: tl.constexpr,
                    CODE_BLOCK: tl.constexpr, BLOCK: tl.constexpr):
    tile, head = tl.program_id(0), tl.program_id(1)
    codes = tl.arange(0, CODE_BLOCK)
    offsets = tl.load(TILE_OFFSETS + codes, codes < ROWS, other=2147483647)
    code = tl.sum((tile >= offsets).to(tl.int32), 0) - 1
    total = tl.load(TILE_OFFSETS + ROWS)
    valid_tile = tile < total
    code = tl.where(valid_tile, code, 0)
    first = tl.load(BOUNDARIES + code)
    last = tl.load(BOUNDARIES + code + 1)
    first_tile = tl.load(TILE_OFFSETS + code)
    position = first + (tile - first_tile) * BLOCK + tl.arange(0, BLOCK)
    valid = valid_tile & (position < last)
    pair = tl.load(PERMUTATION + position, valid, other=0)
    graph = pair // (LENGTH * LENGTH)
    source = (pair // LENGTH) % LENGTH
    destination = pair % LENGTH
    value = tl.load(GRAD + graph * S0 + head * S1 + source * S2 + destination * S3,
                    valid, other=0).to(tl.float32)
    tl.store(PARTIAL + tile * HEADS + head, tl.sum(value, 0))


@triton.jit
def _static_finish(PARTIAL, TILE_OFFSETS, OUT,
                   HEADS: tl.constexpr, BLOCK: tl.constexpr):
    code, head = tl.program_id(0), tl.program_id(1)
    first, last = tl.load(TILE_OFFSETS + code), tl.load(TILE_OFFSETS + code + 1)
    tile = first + tl.arange(0, BLOCK)
    value = tl.load(PARTIAL + tile * HEADS + head, tile < last, other=0)
    tl.store(OUT + code * HEADS + head, tl.sum(value, 0))


class _PackBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table, overrides, layout):
        batch, length, _ = layout.codes.shape
        heads = table.shape[1]
        output = torch.empty(
            (batch, heads, length, length), dtype=table.dtype, device=table.device,
        )
        _pack[(triton.cdiv(output.numel(), 512),)](
            table, overrides, layout.codes, layout.owners, output,
            PAIRS=length * length, HEADS=heads, TOTAL=output.numel(), BLOCK=512,
        )
        ctx.save_for_backward(
            layout.permutation, layout.boundaries, layout.tile_offsets, layout.indices,
        )
        ctx.length, ctx.heads = length, heads
        ctx.rows, ctx.tiles = layout.rows, layout.tiles
        return output

    @staticmethod
    def backward(ctx, grad):
        permutation, boundaries, tile_offsets, indices = ctx.saved_tensors
        heads = ctx.heads
        table_grad = grad.new_empty((ctx.rows, heads))
        override_grad = grad.new_empty((indices.numel(), heads))
        partial = torch.empty(
            (ctx.tiles, heads), dtype=torch.float32, device=grad.device,
        )
        stride = dict(S0=grad.stride(0), S1=grad.stride(1),
                      S2=grad.stride(2), S3=grad.stride(3))
        if override_grad.numel():
            _override_grad[(triton.cdiv(override_grad.numel(), 512),)](
                grad, indices, override_grad, LENGTH=ctx.length,
                HEADS=heads, COUNT=override_grad.numel(), BLOCK=512, **stride,
            )
        _static_partial[(ctx.tiles, heads)](
            grad, permutation, boundaries, tile_offsets, partial,
            LENGTH=ctx.length, HEADS=heads, ROWS=ctx.rows,
            CODE_BLOCK=triton.next_power_of_2(ctx.rows), BLOCK=_TILE, **stride,
        )
        _static_finish[(ctx.rows, heads)](
            partial, tile_offsets, table_grad, HEADS=heads,
            BLOCK=triton.next_power_of_2(ctx.tiles), num_warps=4,
        )
        return table_grad, override_grad, None


def pack_bias(table, overrides, layout):
    """Materialize BHLL without dense intermediate feature tensors."""
    return _PackBias.apply(table, overrides, layout)
