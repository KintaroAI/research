"""F162 CPU audit using direct range sorts and explicit masked FP64 attention."""
import math

import numpy as np
import torch


def select(tokens, arm):
    """Absolute byte indices by descending priority. Empty ranges contain -1."""
    batch, width = tokens.shape
    if not width or width % 128 or arm not in ('Local', 'Random', 'Capitals'):
        raise ValueError('expected whole 128-byte blocks and a sparse arm')
    blocks = width // 128
    levels = (blocks - 1).bit_length()
    result = np.full((batch, blocks, levels, 16), -1, dtype=np.int64)
    if arm == 'Local':
        return torch.from_numpy(result)

    # Directly rank every byte in each interval. Random ranks are shared.
    priority = np.random.default_rng(162).permutation(width)[None, :]
    if arm == 'Capitals':
        raw = tokens.detach().cpu().numpy()
        upper = (raw >= 65) & (raw <= 90)
        marked = upper.copy()
        for shift in range(1, 4):
            marked[:, shift:] |= upper[:, :-shift]
        priority = priority + width * marked

    for block in range(2, blocks):
        end = (block - 1) * 128
        for level in range(levels):
            start = max(0, end - (128 << level))
            order = np.argsort(priority[:, start:end], axis=1)
            result[:, block, level] = start + order[:, -16:][:, ::-1]
            if not start:
                break
            end = start
    return torch.from_numpy(result)


def _visible(tokens, arm):
    batch, width = tokens.shape
    positions = torch.arange(width)
    allowed = positions[None, :] <= positions[:, None]
    if arm == 'Full':
        return allowed.unsqueeze(0).expand(batch, -1, -1)
    selected = select(tokens, arm)
    local = (positions[:, None] // 128 - 1 <= positions[None, :] // 128)
    mask = (allowed & local).repeat(batch, 1, 1)
    for b, row in enumerate(selected):
        for i, indices in enumerate(row):
            mask[b, i * 128:(i + 1) * 128, indices[indices >= 0]] = True
    return mask


def _norm(x, weights, key):
    centered = x - x.mean(-1, keepdim=True)
    rms = (centered.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    return centered / rms * weights[key+'.weight'] + weights[key+'.bias']


def _attention(qkv, allowed):
    batch, width, _ = qkv.shape
    q, k, v = qkv.view(batch, width, 4, 3, 64).transpose(1, 2).unbind(3)

    def unit(x):
        return 8 * x / (x.square().sum(-1, keepdim=True) + 64e-6).sqrt()

    query, key = unit(q), unit(k)
    # Use all columns, including masked future positions. Chunk queries
    # only to keep peak memory reasonable when auditing a batch.
    result = torch.empty_like(query)
    for start in range(0, width, 128):
        rows = slice(start, start+128)
        scores = query[:, :, rows] @ key.transpose(-1, -2) / 8
        scores.masked_fill_(~allowed[:, None, rows], -torch.inf)
        result[:, :, rows] = scores.softmax(-1) @ v
    return result.transpose(1, 2).reshape(batch, width, 256)


@torch.inference_mode()
def forward(model, tokens, arm):
    """Recompute the Dense reader from weights alone, bypassing all hooks."""
    if model.arm != 'Dense' or model.width != 256 or len(model.layers) != 4:
        raise ValueError('expected the four-layer F156 Dense reader')
    weights = {name: tensor.cpu().double() for name, tensor in model.state_dict().items()}
    tokens = tokens.cpu().long()
    allowed = _visible(tokens, arm)
    # The positional table is generated in FP32 even on the double model.
    frequencies = 10000 ** (-torch.arange(0, 256, 2).float() / 256)
    angles = torch.outer(torch.arange(tokens.size(1)).float(), frequencies)
    positions = .015 * torch.stack((angles.sin(), angles.cos()), dim=2).flatten(1)
    table = weights['embed.weight']
    x = table[tokens] + positions
    for i in range(4):
        base = f'layers.{i}.'
        qkv = _norm(x, weights, base+'norm1') @ weights[base+'qkv.weight'][0]
        x = x + _attention(qkv, allowed) @ weights[base+'out.weight'][0]
        u = _norm(x, weights, base+'norm2') @ weights[base+'up.weight'][0]
        hidden = .5 * u * (1 + torch.tanh(math.sqrt(2 / math.pi) * (u + .044715 * u**3)))
        x = x + hidden @ weights[base+'down.weight'][0]
    return _norm(x, weights, 'norm') @ table.T
