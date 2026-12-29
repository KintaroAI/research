"""Opt-in F151 Q/K normalization for the story readers and their FP64 audit.

Use `with normalized():` around construction, training, scoring and verification.
The module patches are process-local. Use a separate process for concurrent
plain runs. Existing models are untouched. New normalized models keep their
hooks after the scope exits, but the reference checker must run inside it.
Pin this file's hash separately, since no model key or original file changes.
"""
from contextlib import ExitStack, contextmanager
from copy import copy
from unittest.mock import patch

import torch

import check_story_depth as audit
import check_story_name
import crossed
import crossed_decode
import crossed_graph
import story_attention
import story_depth
import story_layers
import story_name
import story_sample

# Save unpatched callables once so nested contexts never normalize twice.
_plain_attention = audit.f143.attention
_plain_examine = story_layers.examine


def normalize(z):
    """Match F151 before pooling. Infer three heads for Small or four otherwise."""
    packed = z.unflatten(-1, (-1, 3, crossed.HEAD))
    qk = packed[..., :2, :]
    if qk.dtype != torch.float64:
        qk = qk.float()
    qk = qk * torch.rsqrt(qk.square().mean(-1, keepdim=True) + 1e-6)
    return torch.cat((qk.to(z.dtype), packed[..., 2:, :]), dim=-2).reshape_as(z)


def _project(module, args, output):
    return normalize(output)


class Reader(crossed.Reader):
    """Current reader with the projection hooks installed before any diagnostics."""
    def __init__(self, arm):
        super().__init__('Cross' if arm == 'Exact' else arm)
        if arm == 'Exact':
            self.kind = 'dense'
        for layer in self.layers:
            layer.qkv.register_forward_hook(_project)


def reference_attention(z, arm):
    """Independent vector-length formulation, then F143's explicit attention.

    check_story_depth.fp64_check remaps the context name for Exact and erased
    Tree/Cross. Leave its choice of context separate from projection wiring.
    """
    q, k, v = z.double().reshape(len(z), -1, 3, 64).unbind(2)

    def unit(x):
        length = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        return 8 * x / torch.sqrt(length*length + 64e-6)

    packed = torch.stack((unit(q), unit(k), v), dim=2).reshape_as(z)
    return _plain_attention(packed.to(z.dtype), arm)


class Stream(story_sample.Stream):
    """Use the original batch cache for all six readers, including erased means."""
    def __init__(self, m, b, *, erase=False):
        # The original decoder switches on arm instead of attention kind.
        # Preserve the actual layer modules, channel order and normalization.
        view = copy(m)
        view.arm = 'Dense' if m.kind == 'dense' else 'Cross'
        self.local = m.kind == 'local' or (erase and m.kind == 'tree')
        self.capacity = story_sample.T
        super().__init__(view, b)

    def step(self, byte):
        if self.t >= self.capacity:
            raise ValueError('declared context exhausted')
        logits = super().step(byte)
        # Local/erased paths retain all empty slots, including in later blocks.
        if self.local and self.t % crossed.BLOCK == 0:
            self.prefix[:, :, self.t // crossed.BLOCK].zero_()
        return logits


@torch.no_grad()
def _examine(z, kind):
    """Extend story_layers' dense/tree diagnostic to Local's empty remote slots."""
    if kind != 'local':
        return _plain_examine(z, kind)
    b, t, _ = z.shape
    block = crossed.BLOCK
    packed = z.unflatten(-1, (-1, 3, 64))
    q, k, v = packed.transpose(1, 2).unbind(3)
    empty = (t//block-1).bit_length()
    probabilities, attended = [], []
    for end in range(block, t+1, block):
        start = max(0, end-2*block)
        padding = empty + max(0, 2*block-end)
        zeros = q.new_zeros(b, q.size(1), padding, 64)
        keys = torch.cat((zeros, k[:, :, start:end]), dim=2)
        values = torch.cat((zeros, v[:, :, start:end]), dim=2)
        p = (q[:, :, end-1:end] @ keys.transpose(-1, -2) / 8).softmax(-1)
        probabilities.append(p)
        attended.append(p @ values)
    expected = torch.cat(attended, dim=2).transpose(1, 2).flatten(2)
    actual = crossed.attend(packed, kind)[:, block-1::block]
    torch.testing.assert_close(expected, actual, atol=1e-8, rtol=1e-8)
    p = torch.cat(probabilities, dim=2)
    counts = p.amax(-1) > .999
    return dict(n=counts.numel(), near_one=int(counts.sum()), by_head=counts.sum((0, 2)).tolist(),
                bits=float(-torch.special.xlogy(p, p).sum(-1).mean()/torch.log(p.new_tensor(2.))),
                max_error=float((actual-expected).abs().max()),
                query_rms=float(q.square().mean().sqrt()), key_rms=float(k.square().mean().sqrt()))


@contextmanager
def normalized(*, capacity=None):
    """Enable F151 inside the scope. Optionally set sampler and name-probe width.

    The trainer and corpus keep their native settings. Use story_long.native()
    for an 8192-byte training scope. story_long.sample sets capacity itself.
    """
    if capacity not in (None, 2048, 8192):
        raise ValueError('use 2048 or 8192 for the sampler and name probe')
    with ExitStack() as stack:
        def bind(module, key, value):
            stack.enter_context(patch.object(module, key, value))

        # story_long.base and check_story_long.short are these same modules.
        # story_pair uses story_sample. Imported load_model functions in
        # story_layers and story_name look up Reader in check_story_depth.
        for module in (story_depth, audit, story_attention, story_sample,
                       check_story_name, crossed_decode, crossed_graph, audit.f143):
            bind(module, 'Reader', Reader)
        bind(story_name, 'Stream', Stream)
        bind(story_sample, 'Stream', Stream)
        bind(story_layers, 'examine', _examine)
        bind(audit.f143, 'attention', reference_attention)
        if capacity is not None:
            bind(story_sample, 'T', capacity)
            bind(story_name, 'T', capacity)
            bind(check_story_name, 'WIDTH', capacity)
        yield
