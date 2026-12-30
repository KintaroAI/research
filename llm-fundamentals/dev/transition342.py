"""Post hoc F342 check from raw documents. Compute each next-ID distribution once,
without the query, then cross-score all four possible query starts by ID only.
"""
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from audit257 import digest, load
from story_corpus import BASE
from subword_model import Reader

eq = np.testing.assert_array_equal


def source(out, data):
    f257 = data/'exp_00257/001_corpus'
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    piece = [bytes.fromhex(t) for t in load(f257/'pieces.json')]
    meta = load(out/'source.json')
    assert meta['rows'] == digest(out/'rows.json') and meta['panel'] == digest(out/'panel.npz')
    rows = load(out/'rows.json')
    assert {r['shard'] for r in rows} == {'data41.json'}
    raw = load(BASE/'data41.json')
    panel = np.load(out/'panel.npz')
    order = panel['arrival'][128:]
    assert order.shape == (2048, 4)
    x = np.empty((8192, 192), dtype='i8')
    splits = np.empty(len(x), dtype=bool)
    for i, ri in enumerate(order.ravel()):
        row = rows[ri]
        s = raw[row['index']]['story'].strip()
        ids = tok.encode(s, add_special_tokens=False).ids
        j = row['offset'] + 64
        assert j-64 > 0 and j+128 < len(ids)
        # Reconstruct from four disjoint pieces and verify the byte boundary.
        decode = lambda seq: b''.join(piece[t] for t in seq)
        left = decode(ids[:j-64])
        a = decode(ids[j-64:j])
        b = decode(ids[j:j+96])
        right = decode(ids[j+96:])
        assert left + a + b + right == s.encode()
        splits[i] = a[-1:].isalpha() and b[:1].isalpha()
        x[i, :64] = ids[j-64:j]
        x[i, 64:160] = ids[j:j+96]
        x[i, 160:] = ids[j+96:j+128]
        eq(x[i], panel['windows'][ri])
    trial = panel['trials'][512:] - 512
    eq(np.sort(trial), np.arange(8192))
    # Explicitly unpack trial rows. Each query has four possible records.
    price = np.load(out/'signals.npz')['price']
    cost = np.empty((2048, 4, 4, 96), dtype='f8')
    for i, flat in enumerate(trial):
        g, q = divmod(flat, 4)
        cost[g, q] = price[i]
    return x, splits, cost


def stats(matrix, keep=None):
    """Rows are observed query starts, columns candidate records."""
    n, k, _ = matrix.shape
    correct = matrix.diagonal(axis1=1, axis2=2)
    other = matrix[:, ~np.eye(k, dtype=bool)].reshape(n, k, k-1)
    if keep is not None:
        include = keep.reshape(n, k)
        correct, other = correct[include], other[include]
    margin = other.min(-1)-correct
    return dict(n=int(correct.size), wins=int((margin > 0).sum()),
                ties=int((margin == 0).sum()), mean_right=float(correct.mean()),
                mean_other=float(other.mean()), min_margin=float(margin.min()))


def cross(loss, y, k=4):
    """Direct independent indexing rather than tiling pair inputs."""
    n = len(y)//k
    matrix = np.empty((n, k, k), dtype='f8')
    for column in range(k):
        row = loss[column::k]
        matrix[:, :, column] = row[np.arange(n)[:, None], y.reshape(n, k)]
    return matrix


def explicit(weights, ids):
    """FP32 check of the Reader without flash attention, autocast or model.forward."""
    length = ids.shape[1]
    theta = torch.arange(length)[:, None] * 10000.**(-torch.arange(32)/32)
    c, s = theta.cos().cuda(), theta.sin().cuda()
    mask = torch.ones(length, length, dtype=torch.bool, device='cuda').triu(1)
    table = weights['table.weight']
    hidden = table[ids]

    def rot(t):
        t = t / (t.square().mean(-1, keepdim=True)+1e-6).sqrt()
        a, b = t.chunk(2, dim=-1)
        return torch.cat((a*c - b*s, a*s + b*c), dim=-1)

    def norm(prefix, x):
        return F.layer_norm(x, (256,), weights[prefix+'.weight'], weights[prefix+'.bias'])

    for i in range(4):
        prefix = 'layers.'+str(i)+'.'
        x = norm(prefix+'in_norm', hidden)
        qkv = x @ weights[prefix+'qkv.weight'].T
        q, k, v = [part.unflatten(-1, (4, 64)).transpose(1, 2) for part in qkv.chunk(3, dim=-1)]
        attention = (rot(q) @ rot(k).transpose(-1, -2))/8
        attention.masked_fill_(mask, -torch.inf)
        mix = (attention.softmax(-1) @ v).transpose(1, 2).flatten(-2)
        hidden = hidden + mix @ weights[prefix+'proj.weight'].T
        ff = norm(prefix+'ff_norm', hidden)
        for layer in ['ff.0.', 'ff.2.']:
            ff = ff @ weights[prefix+layer+'weight'].T + weights[prefix+layer+'bias']
            if layer == 'ff.0.':
                ff = F.gelu(ff)
        hidden = hidden + ff
    return norm('norm', hidden[:, -2:]) @ table[:10000].T


def costs(logits):
    return (-logits.double().log_softmax(-1)/math.log(2)).cpu().numpy()


def strict_comparison(first, original, y, direct):
    out = stats(first)
    out.update(top1=int((direct.argmin(-1) == y).sum()),
               max_difference=float(np.abs(first-original).max()))
    return out


def choices(y, loss, last):
    """Same records with new competitors. All assignment changes ignore answer probabilities."""
    rng = np.random.default_rng(34291)
    result = {}
    perm = rng.permutation(len(y))
    for k in (4, 8, 16, 64):
        result['regroup'+str(k)] = stats(cross(loss[perm], y[perm], k))
    # Shuffle the starting ID across banks for a damaged-query control.
    result['shuffled'] = stats(cross(loss, y[perm]))
    # Restrict to four records ending in the same subword. Use all complete groups.
    index = defaultdict(list)
    for row in perm:
        index[last[row]].append(row)
    ix = np.asarray([j for group in index.values() for j in group[:len(group)//4*4]])
    result['same_last'] = stats(cross(loss[ix], y[ix]))
    return result


def full_suffix(model, x, archived):
    """Regenerate each pair's observed ID costs without row flattening across addresses."""
    raw = x.reshape(-1, 4, 192)
    # Direct permutations of the group index, preserving the candidate and source labels.
    sel = np.random.default_rng(34292).permutation(len(raw))[:128]
    part = raw[sel]
    check = np.empty((128, 4, 4, 96), dtype='f8')
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        for origin in range(4):
            suffix = part[:, origin, 64:160]
            for record in range(4):
                pair = np.column_stack((part[:, record, :64], suffix))
                inp = torch.as_tensor(pair, device='cuda')
                for i, seq in enumerate(inp.split(32)):
                    for j in (0, 32, 64):
                        end = 95+j
                        logits = model(seq[:, :end], (slice(None), slice(end-32, end)))
                        loss = -logits.double().log_softmax(-1)
                        vals = loss.gather(-1, seq[:, end-31:end+1, None])/math.log(2)
                        check[32*i:32*i+32, origin, record, j:j+32] = vals[..., 0].cpu().numpy()
    eq(check, archived[sel])
    return int(check.size)


@torch.inference_mode()
def main(out, data, cache):
    assert load(out/'scores.json') == load(out/'verified.json')
    torch.cuda.set_per_process_memory_fraction(.30)
    assert torch.get_float32_matmul_precision() == 'highest'
    x, splits, observed = source(out, data)
    y = x[:, 64]
    original = observed[..., 0]
    info = dict(report=digest(out/'verified.json'), code=digest(Path(__file__)),
                source=digest(out/'source.json'), signals=digest(out/'signals.npz'))
    info['observed_length'] = {str(n):stats(observed[..., :n].sum(-1)) for n in (1, 2, 4, 8, 16, 32, 64, 96)}
    info['adjacent_same_id'] = int((x[:, 63] == y).sum())
    info['omit_same_or_word_split'] = stats(original, ~splits & (x[:, 63] != y))
    info['word_split'] = stats(original, splits)
    dup = same = 0
    for g, group in enumerate(y.reshape(-1, 4)):
        for i in range(4):
            for j in range(i):
                if group[i] == group[j]:
                    eq(original[g, i], original[g, j])
                    dup += 1
                same += int(x[4*g+i, 63] == x[4*g+j, 63])
    info.update(duplicate_initial_pairs=dup, duplicate_final_pairs=same)
    print('Observed and source checks', info)
    f258 = data/'exp_00258/001_dense'
    file = f258/'terminal.pt'
    assert digest(file) == load(f258/'verified.json')['training']['weights']
    model = Reader()
    model.load_state_dict(torch.load(file, map_location='cpu', weights_only=True))
    model = model.requires_grad_(False).cuda().eval()
    weights = model.state_dict()
    ids = torch.as_tensor(x[:, :64].copy(), device='cuda')
    # Process in reverse source order. The model never sees a query ID.
    order = torch.arange(len(ids)-1, -1, -1, device='cuda')
    for mode in ('padding', 'prefix', 'explicit'):
        direct = np.empty((len(y), 10000), dtype='f8')
        shifted = np.empty((len(y), 4), dtype='f8')
        for ix in order.split(32):
            part = ids[ix]
            if mode == 'explicit':
                z = explicit(weights, part)
                # The earlier output consumes the first 63 IDs, so the last ID is missing.
                early = costs(z[:, 0])
                shifted[ix.cpu().numpy()] = early[np.arange(len(ix))[:, None],
                                                 y.reshape(-1, 4)[ix.cpu().numpy()//4]]
                logits = z[:, 1]
            else:
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
                    if mode == 'padding':
                        padded = F.pad(part, (0, 31), value=0)
                        logits = model(padded, (slice(None), slice(63, 95)))[:, 0]
                    else:
                        logits = model(part, (slice(None), slice(63, 64)))[:, 0]
            direct[ix.cpu().numpy()] = costs(logits)
        first = cross(direct, y)
        info[mode] = strict_comparison(first, original, y, direct)
        print(mode, info[mode])
        if mode == 'padding':
            eq(first, original)
        if mode == 'explicit':
            info['one_early'] = stats(shifted.reshape(-1, 4, 4).transpose(0, 2, 1))
            info['one_late'] = stats(cross(direct, x[:, 65]))
            info['controls'] = choices(y, direct, x[:, 63])
            singles = np.stack([costs(explicit(weights, row[None, :])[:, -1])[0] for row in ids[:128]])
            info['singles_max_difference'] = float(np.abs(singles-direct[:128]).max())
            info['singles'] = stats(cross(singles, y[:128]))
            info['same_batched'] = stats(first[:32])
            assert info['singles_max_difference'] < .001
        del direct
    info['suffix_rechecked'] = full_suffix(model, x, observed)
    print('Independent checks', info)
    path = out/'transition.json'
    if path.exists():
        assert load(path) == info
        print('Verified post hoc checks')
    else:
        with path.open('x') as f:
            json.dump(info, f, sort_keys=True, allow_nan=False)
            f.write('\n')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
