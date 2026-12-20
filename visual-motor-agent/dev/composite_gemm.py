"""Task 00222. Grouped float32 linear maps with dynamic counts and fixed CUDA graph shapes.

Input rows are already sorted by expert. Each expert runs only on its assigned rows.
No expert capacities or token dropping. The forward and input-gradient launches
have space for one extra 32-row tile per expert. Unused tiles return immediately.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _apply(x, weight, prefix, blocks, out, ADJOINT: tl.constexpr):
    batch = tl.program_id(0)
    lane = tl.arange(0, 32)
    group = tl.sum((tl.load(blocks + lane, mask=lane < 20, other=2147483647) <= batch).to(tl.int32), 0)
    if group >= 20:
        return
    base = tl.load(prefix + group)
    limit = tl.load(prefix + group + 1)
    prior = tl.load(blocks + group - 1, mask=group > 0, other=0)
    row = base + (batch - prior)*32 + lane
    col = tl.program_id(1)*32 + lane
    w = weight + group*192*192
    value = tl.full((32, 32), 0., tl.float32)
    for j in tl.static_range(6):
        k = j*32 + lane
        a = tl.load(x + row[:, None]*192 + k[None, :], mask=row[:, None] < limit, other=0.)
        if ADJOINT:
            b = tl.load(w + k[:, None]*192 + col[None, :])
        else:
            b = tl.load(w + k[:, None] + col[None, :]*192)
        value = tl.dot(a, b, value, input_precision="ieee")
    tl.store(out + row[:, None]*192 + col[None, :], value, mask=row[:, None] < limit)


@triton.jit
def _weight_grad(x, dy, prefix, out):
    group = tl.program_id(0)
    start = tl.load(prefix + group)
    limit = tl.load(prefix + group + 1)
    lane = tl.arange(0, 32)
    i = tl.program_id(1)*32 + lane
    j = tl.program_id(2)*32 + lane
    value = tl.full((32, 32), 0., tl.float32)
    for begin in range(start, limit, 32):
        row = begin + lane
        a = tl.load(dy + row[None, :]*192 + i[:, None], mask=row[None, :] < limit, other=0.)
        b = tl.load(x + row[:, None]*192 + j[None, :], mask=row[:, None] < limit, other=0.)
        value = tl.dot(a, b, value, input_precision="ieee")
    tl.store(out + group*192*192 + i[:, None]*192 + j[None, :], value)


def project(x, weight, prefix, blocks, adjoint):
    out = torch.empty_like(x)
    _apply[(triton.cdiv(len(x), 32)+19, 6)](x, weight, prefix, blocks, out, adjoint)
    return out


class Grouped(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, prefix, blocks):
        if (x.ndim != 2 or x.shape[1] != 192 or weight.shape != (20, 192, 192)
                or prefix.shape != (21,) or blocks.shape != (20,)
                or x.dtype != torch.float32 or weight.dtype != torch.float32
                or not (x.is_contiguous() and weight.is_contiguous())):
            raise ValueError("Expected contiguous 192-wide routed rows and 20 linear maps")
        ctx.save_for_backward(x, weight, prefix, blocks)
        return project(x, weight, prefix, blocks, False)

    @staticmethod
    def backward(ctx, dy):
        x, weight, prefix, blocks = ctx.saved_tensors
        dy = dy.contiguous()
        dx = project(dy, weight, prefix, blocks, True)
        dw = torch.empty_like(weight)
        _weight_grad[(20, 6, 6)](x, dy, prefix, dw)
        return dx, dw, None, None
