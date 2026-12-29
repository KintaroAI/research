"""F143 checkpoint audit. Reuse Reader for inference and check it on CPU.

Rebuild the held data, scores, cost counts and decisions independently.
A separate CPU implementation checks full logits on one real window per
architecture. Timings are audited from the recorded samples, never rerun.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from crossed import Reader
from tiny_experts import FILES, STORIES


TEXT = ('Dense', 'Small', 'Tree', 'Fixed', 'Random', 'Cross', 'Local')
CUE = ('Dense', 'Cross', 'Local')
SEEDS = (1431, 1432)
T = 2048
B = 128


def require(condition, message):
    if not condition:
        raise ValueError(message)


def shapes(arm):
    d = 192 if arm == 'Small' else 256
    g = 1 if arm in ('Dense', 'Small', 'Tree') else 2
    p = d // g
    result = {'embed.weight': (256, d), 'norm.weight': (d,), 'norm.bias': (d,)}
    for i in range(4):
        base = f'layers.{i}.'
        for name in ('norm1', 'norm2'):
            for key in ('weight', 'bias'):
                result[base + name + '.' + key] = (d,)
        for name, dim in zip(('qkv', 'out', 'up', 'down'),
                             ((p, 3*p), (p, p), (p, 4*p), (4*p, p))):
            result[base + name + '.weight'] = (g, *dim)
    return result


def parameters(arm):
    return sum(map(math.prod, shapes(arm).values()))


def cost(arm, t):
    specs = shapes(arm)
    width = specs['embed.weight'][1]
    weights = sum(math.prod(s) for s in specs.values() if len(s) == 3)
    if arm in ('Dense', 'Small'):
        slots = sum(range(1, t+1))
        full = t
    else:
        extra = B + math.ceil(math.log2(t//B))  # Includes empty slots.
        slots = sum(extra + i % B + 1 for i in range(t))
        full = B + extra
    return dict(projection_macs=t*weights, output_macs=t*width*256,
                causal_slots=slots, attention_macs=slots*64*(width//64)*2*4,
                rectangle_per_head=t*full)


def attention(projected, arm):
    """Direct softmax by chunk. Recompute older means from individual tokens."""
    n = len(projected)
    q, k, v = projected.reshape(n, -1, 3, 64).transpose(0, 1).unbind(2)
    kv = torch.cat((k, v), -1)
    out = []
    for i in range(0, n, B):
        end = i+B
        if arm in ('Dense', 'Small'):
            keys, vals = k[:, :end], v[:, :end]
        else:
            # Walk backwards, consuming the previous block, then 1, 2, 4...
            # more blocks. The order of these past keys is immaterial.
            past = max(0, i-B)
            sources = []
            if not i:
                sources.append(kv.new_zeros(kv.size(0), B, kv.size(2)))
            size = B
            while size < n:
                lo = max(0, past-size)
                mean = kv.new_zeros(kv.size(0), 1, kv.size(2))
                if arm != 'Local' and past > lo:
                    mean = kv[:, lo:past].mean(1, keepdim=True)
                sources.append(mean)
                past, size = lo, size*2
            sources.append(kv[:, max(i-B, 0):end])
            keys, vals = torch.cat(sources, 1).chunk(2, -1)
        logits = q[:, i:end] @ keys.transpose(1, 2) / 8
        logits[:, :, -B:].masked_fill_(torch.ones(B, B, dtype=torch.bool).triu(1), -torch.inf)
        out.append((logits.softmax(-1) @ vals).transpose(0, 1).flatten(1))
    return torch.cat(out)


def reference(tokens, state, arm):
    """Single example in FP64. Undo each permuted layer immediately."""
    table = state['embed.weight']
    d = table.size(1)
    freq = 10000 ** (-torch.arange(0, d, 2).float()/d)
    angle = torch.outer(torch.arange(len(tokens)).float(), freq)
    pos = torch.stack((angle.sin(), angle.cos()), -1).flatten(1) * .015
    x = table[tokens] + pos
    order = torch.arange(d)
    if arm in ('Cross', 'Local'):
        a, b, c, e = order.chunk(4)
        order = torch.cat([a, c, b, e])
    elif arm == 'Random':
        order = torch.randperm(d, generator=torch.Generator().manual_seed(7143))

    def norm(x, key):
        var, mean = torch.var_mean(x, -1, correction=0, keepdim=True)
        return (x-mean) / torch.sqrt(var+1e-5) * state[key+'.weight'] + state[key+'.bias']

    for i in range(4):
        base = f'layers.{i}.'

        def linear(x, name):
            return x @ torch.block_diag(*state[base+name+'.weight'].unbind())

        if i % 2:
            x = x[:, order]
        z = attention(linear(norm(x, base+'norm1'), 'qkv'), arm)
        x = x + linear(z, 'out')
        u = linear(norm(x, base+'norm2'), 'up')
        gelu = u * .5 * (1 + torch.tanh(math.sqrt(2/math.pi)*(u + .044715*u**3)))
        x = x + linear(gelu, 'down')
        if i % 2:
            x = x[:, order.argsort()]
    return norm(x, 'norm') @ table.T


def checkpoint(folder, task, arm, seed, sample=None):
    name = folder / f'{task}-{arm}-{seed}'
    record = json.loads(name.with_suffix('.json').read_text())
    state = torch.load(name.with_suffix('.pt'), weights_only=True, map_location='cpu')
    require((record['arm'], record['seed'], record['params']) == (arm, seed, parameters(arm)),
            f'{name} identity or parameter count')
    require({k: tuple(p.shape) for k, p in state.items()} == shapes(arm), f'{name} shapes')
    require(all(torch.isfinite(p).all() for p in state.values()), f'{name} invalid weights')
    model = Reader(arm).eval()
    model.load_state_dict(state)
    if sample is not None:
        model.double()
        expected = reference(sample, model.state_dict(), arm)
        actual = model(sample[None])[0]
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)
        print(name.name, 'CPU max logit error', (actual-expected).abs().max().item())
        model.float()
    return model.cuda(), record


def shard(name):
    raw = (STORIES / (name + '.json')).read_bytes()
    require(sha256(raw).hexdigest() == FILES[name], name + ' checksum')
    stories = [row['story'].strip() for row in json.loads(raw)]
    return '\n\n'.join(filter(None, stories)).encode('utf-8')


def held_data(setup):
    held = shard('data00')[:256*T+1]
    require(sha256(held).hexdigest() == setup['held_sha'], 'held bytes')
    inputs = np.frombuffer(held[:-1], np.uint8).reshape(256, T)
    targets = np.frombuffer(held[1:], np.uint8).reshape(256, T)
    held_rows = {row.tobytes() for row in targets}
    pool = shard('data02')
    for seed in SEEDS:
        order = torch.randperm((len(pool)-1)//T, generator=torch.Generator().manual_seed(seed))
        examples = [pool[j*T:(j+1)*T+1] for j in order[:9600].tolist()]
        require(len(examples) == 9600 and held_rows.isdisjoint(r[1:] for r in examples),
                f'{seed} training windows or target overlap')
        draws = b''.join(examples)
        require(sha256(draws).hexdigest() == setup['draws'][str(seed)], f'{seed} draw digest')
        x = np.frombuffer(draws, np.uint8).reshape(-1, T+1)
        count = np.full((256, 256), .5)
        np.add.at(count, (x[:, :-1], x[:, 1:]), 1.)
        score = (np.log2(count.sum(1)[inputs])-np.log2(count[inputs, targets])).mean()
        np.testing.assert_allclose(score, setup['bigram'][str(seed)], rtol=0, atol=1e-12)
        print(seed, 'bigram', score)
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


def score_text(model, inputs, targets, saved, erase=False):
    """Double precision log partition, then select the observed next byte."""
    pieces = []
    for i in range(0, 256, 8):
        x = inputs[i:i+8]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = model(x, erase=erase)
            if i == 0:
                cuts = x.new_tensor([1, 127, 128, 129, 256, 1024, 1537, 2047])
                before = torch.arange(T, device=x.device) < cuts[:, None]
                changed = model(torch.where(before, x, 255-x), erase=erase)
                require(torch.equal(changed[before], z[before]), 'future affected earlier logits')
                require(not torch.equal(changed[~before], z[~before]), 'suffix test insensitive')
        scores = z.double()
        truth = scores.gather(2, targets[i:i+8, :, None]).squeeze(2)
        pieces.append((scores.logsumexp(-1) - truth) / math.log(2))
    bits = torch.cat(pieces).cpu().numpy()
    require(bits.shape == (256, T) and np.isfinite(bits).all(), 'invalid byte scores')
    bpb = bits.mean()
    edge = bits[:, np.arange(T) % B < 16].mean()  # Input offsets, including block 0.
    np.testing.assert_allclose([bpb, edge], [saved['bpb'], saved['edge']], rtol=0, atol=1e-7)
    return float(bpb), float(edge)


def text_check(folder, setup):
    inputs, targets = held_data(setup)
    sample = inputs[0]
    inputs, targets = inputs.cuda(), targets.cuda()
    quality, wiring = [], []
    for seed in SEEDS:
        losses = {}
        for arm in TEXT:
            model, row = checkpoint(folder, 'text', arm, seed, sample if seed == SEEDS[0] else None)
            hist = row['history']
            require([v['step'] for v in hist] == [0, 100, 400, 1200] and
                    all(0 < v[key] < math.inf for v in hist for key in ('bpb', 'edge')) and
                    hist[0]['bpb'] - hist[2]['bpb'] >= .5, f'{arm} {seed} history')
            bpb, edge = score_text(model, inputs, targets, hist[-1])
            print(seed, arm, 'bpb', bpb, 'edge', edge)
            losses[arm] = bpb
            if arm == 'Cross':
                print(seed, 'Cross erased bpb, edge', *score_text(
                    model, inputs, targets, row['erased'], erase=True))
        cross = losses['Cross']
        quality.append(cross < setup['bigram'][str(seed)] and cross <= losses['Dense']+.20)
        wiring.append(cross < min(losses['Fixed'], losses['Random']))
    return all(quality), all(wiring)


def cue_cases():
    def fillers(seed, n):
        return np.random.default_rng(seed).integers(65, 91, (n, T), dtype=np.uint8)

    # The last query can reach at most five blocks via four local layers.
    rows = fillers(143999, 192)
    suffixes = {row[-5*B:].tobytes() for row in rows}
    require(len(suffixes) == 192, 'repeated held cue filler')
    for seed in SEEDS:
        train = fillers(seed + 143000, 240)
        require(suffixes.isdisjoint(row[-5*B:].tobytes() for row in train), 'seen cue filler')
    cases = torch.tensor(rows, dtype=torch.long).view(3, 64, 1, T).repeat(1, 1, 8, 1)
    for group, start in zip(cases, [0, 4*B, 8*B]):
        for digit in range(8):
            group[:, digit, start:start+B] = ord('0')+digit
    oracle = cases.amin(dim=-1) - ord('0')  # All filler bytes are capital letters.
    require(torch.equal(oracle, torch.arange(8).expand_as(oracle)), 'unbalanced cue task')
    return cases, oracle


def cue_check(folder):
    cases, oracle = cue_cases()
    cases = cases.cuda()
    passed = True
    for seed in SEEDS:
        for arm in CUE:
            model, row = checkpoint(folder, 'cue', arm, seed)
            require([v['step'] for v in row['history']] == list(range(40, 241, 40)) and
                    all(math.isfinite(v['loss']) for v in row['history']), 'cue history')
            for key in ('accuracy', 'erased'):
                erased = key == 'erased'
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    scores = torch.stack([model(x, last=True, erase=erased)[:, 48:56]
                                          for x in cases.flatten(0, 1)]).view(3, 64, 8, 8)
                require(torch.isfinite(scores).all(), 'invalid digit logits')
                if arm == 'Local' or (arm == 'Cross' and erased):
                    require(torch.equal(scores, scores[:, :, :1].expand_as(scores)),
                            'remote cue changed local logits')
                hits = (scores.argmax(-1).cpu() == oracle).sum((1, 2)).numpy()
                np.testing.assert_array_equal(hits/512, row[key])
                print(seed, arm, key, 'correct of 512', hits.tolist())
            if arm != 'Cross':
                require(row['accuracy'] == row['erased'], 'unexpected erasure effect')
            if arm == 'Local':
                passed &= row['accuracy'] == [.125]*3
            else:
                passed &= min(row['accuracy']) >= .90
    return passed


def middle(samples):
    require(len(samples) == 5 and all(0 < x < math.inf for x in samples), 'timing samples')
    return median(samples)


def timing_check(data):
    medians = {}
    require(all(row['b'] == 1 for row in data['rows']) and
            all(row['b'] == 8 for row in data['training_shape']), 'timing batch assignment')
    for row in data['rows'] + data['training_shape']:
        b, t, arm = row['b'], row['t'], row['arm']
        key = b, t, arm
        require(key not in medians and arm in TEXT, f'duplicate or invalid timing {key}')
        require(row['params'] == parameters(arm) and row['cost'] == cost(arm, t),
                f'parameter or work count {key}')
        require(all(0 < row[k] < math.inf for k in ('peak_mib', 'forward_peak_mib')),
                f'invalid allocation {key}')
        medians[key] = middle(row['forward_ms']), middle(row['update_ms'])
    sizes = [(1, 2**p) for p in range(9, 16)] + [(8, T)]
    arms = ('Dense', 'Small', 'Tree', 'Cross', 'Local')
    require(medians.keys() == {(b, t, arm) for b, t in sizes for arm in arms}, 'timing coverage')
    for b, t in sizes:
        dense, cross = (medians[b, t, arm] for arm in ('Dense', 'Cross'))
        print(b, t, 'Dense/Cross median forward, update', dense[0]/cross[0], dense[1]/cross[1])
    widths = (256, 512, 1024, 2048)
    projection = {}
    for row in data['projections']:
        w, g = row['width'], row['groups']
        require((w, g) not in projection and row['weights']*g == 12*w*w and
                0 < row['peak_mib'] < math.inf, 'projection benchmark')
        projection[w, g] = middle(row['forward_ms'])
    require(projection.keys() == {(w, g) for w in widths for g in (1, w//128)}, 'width coverage')
    for w in widths:
        print(w, 'dense/grouped projection time', projection[w, 1]/projection[w, w//128])
    return medians[1, 16384, 'Dense'][1] / medians[1, 16384, 'Cross'][1] >= 1.2


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    folder = parser.parse_args().out
    setup = json.loads((folder/'setup.json').read_text())
    timing = json.loads((folder/'timing.json').read_text())
    require(setup['gpu'] == timing['gpu'] == torch.cuda.get_device_name(), 'GPU mismatch')
    speed = timing_check(timing)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        text, wiring = text_check(folder, setup)
        cue = cue_check(folder)
    print('Audit passed. Pilot decisions:', json.dumps(dict(
        text=text, cue=cue, speed=speed, wiring=wiring, joint=text and cue and speed)))


if __name__ == '__main__':
    main()
