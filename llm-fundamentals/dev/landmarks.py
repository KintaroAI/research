"""F162. Frozen Dense with local attention and exact older byte positions."""
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from crossed import BLOCK, HEAD, sinusoid
from story_normalized import Reader

KEEP = 16
ARMS = ('Full', 'Local', 'Random', 'Capitals')


@lru_cache(maxsize=16)
def _ranks(length, device):
    order = np.random.default_rng(162).permutation(length)
    return torch.as_tensor(order, dtype=torch.long, device=device)


def _delay(rows, n):
    """Shift by n blocks. Missing earlier blocks have priority and index -1."""
    return F.pad(rows[:, :-n], (0, 0, n, 0), value=-1)


def select(tokens, arm):
    """Return [batch, blocks, levels, 16] older indices in priority order.

    At scale s each running list at j covers the s blocks ending at
    j inclusive, clipped at the start. For query block i use j=i-s-1.
    Merging two top lists suffices since an omitted position already
    has 16 higher priorities in its own half. Cost is linear per level.
    """
    b, t = tokens.shape
    if t <= 0 or t % BLOCK:
        raise ValueError('supply complete nonempty 128-byte blocks')
    if arm not in ('Local', 'Random', 'Capitals'):
        raise ValueError('select applies only to restricted visibility')
    m = t // BLOCK
    levels = (m-1).bit_length()
    if arm == 'Local' or not levels:
        return tokens.new_full((b, m, levels, KEEP), -1, dtype=torch.long)
    scores = _ranks(t, tokens.device).expand(b, -1)
    if arm == 'Capitals':
        upper = (tokens >= 65) & (tokens <= 90)
        # Look back across block boundaries, never ahead.
        marked = F.pad(upper, (3, 0)).unfold(1, 4, 1).any(dim=-1)
        scores = scores + t * marked.long()
    values, index = scores.reshape(b, m, BLOCK).topk(KEEP, dim=-1)
    index = index + BLOCK * torch.arange(m, device=tokens.device)[None, :, None]
    result = []
    for level in range(levels):
        s = 1 << level
        result.append(_delay(index, s+1))
        if level + 1 < levels:
            joined = torch.cat((values, _delay(values, s)), dim=-1)
            values, winners = joined.topk(KEEP, dim=-1)
            index = torch.cat((index, _delay(index, s)), dim=-1).gather(-1, winners)
    return torch.stack(result, dim=2)


def _layout(tokens, arm):
    """Pack block-local positions and a bounded number of distant keys."""
    b, t = tokens.shape
    m = t // BLOCK
    queries = torch.arange(t, device=tokens.device).view(m, BLOCK)
    local = torch.cat((queries - BLOCK, queries), dim=-1).expand(b, -1, -1)
    remote = select(tokens, arm).flatten(2)
    positions = local if arm == 'Local' else torch.cat((remote, local), dim=-1)
    # Before clamping invalid indices for the gather, give them zero probability.
    allowed = (positions[:, :, None, :] >= 0) & (positions[:, :, None, :] <= queries[:, :, None])
    base = torch.arange(b, device=tokens.device)[:, None, None] * t
    gather = (positions.clamp_min(0) + base).flatten(0, 1)
    return gather, allowed.flatten(0, 1).unsqueeze(1)


def _attend(packed, gather, allowed):
    b, t, heads, _, d = packed.shape
    q = packed[..., 0, :].reshape(-1, BLOCK, heads, d).transpose(1, 2)
    kv = packed[..., 1:, :].flatten(0, 1)[gather]
    k, v = kv.transpose(1, 2).unbind(3)
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
    return y.transpose(1, 2).reshape(b, t, heads*d)


@torch.inference_mode()
def forward(model, tokens, arm):
    """Use the same visibility at every layer. Leave all model state intact."""
    if not isinstance(model, Reader) or model.arm != 'Dense' or model.kind != 'dense':
        raise ValueError('F162 requires normalized Dense')
    if any(len(layer.qkv._forward_hooks) != 1 for layer in model.layers):
        raise ValueError('expected one normalization hook per projection')
    if tokens.ndim != 2 or tokens.size(1) <= 0 or tokens.size(1) % BLOCK:
        raise ValueError('supply batches of complete nonempty 128-byte blocks')
    if tokens.dtype == torch.uint8:
        tokens = tokens.long()
    if arm == 'Full':
        return model(tokens)
    gather, allowed = _layout(tokens, arm)
    x = model.embed(tokens) + sinusoid(model.width, tokens.device)[:tokens.size(1)]
    for layer in model.layers:
        qkv = layer.qkv(layer.norm1(x)).unflatten(-1, (-1, 3, HEAD))
        x = x + layer.out(_attend(qkv, gather, allowed))
        x = x + layer.down(F.gelu(layer.up(layer.norm2(x)), approximate='tanh'))
    return F.linear(model.norm(x), model.embed.weight)
