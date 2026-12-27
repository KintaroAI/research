"""F00025. Keep the selector independent of the sources and their boundaries."""
import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
import torch

import tiny_experts as te

SIZE = 32768
FAMILIES = {'Dense': (200, 0), 'Singles': (2000, 1)}
COSTS = ('old', 'final', 'half', 'window', 'hard', 'filter', 'source')


def fresh_texts():
    words = te.SHAKESPEARE.read_bytes()
    assert te.digest(words) == te.FILES['A']
    start = te.EVAL + 1
    cut = int(len(words)*.9)
    raw = (words[cut:], te.story_bytes('data00'))
    texts = tuple(x[start:start+SIZE] for x in raw)
    assert all(len(x) == SIZE for x in texts) and start > te.EVAL
    return texts


def build_stream(texts, scale, first, seed=2725):
    """The selector gets neither the visit length nor which source comes first."""
    n = len(texts[0])
    assert n == len(texts[1]) and first in (0, 1)
    rng = random.Random(seed + scale)
    chunks = []
    src = []
    start = 0
    while start < n:
        end = min(start + (rng.randint(scale//2, 3*scale//2) if scale else n), n)
        for s in (first, 1-first) if scale else (first,):
            chunks.append(texts[s][start:end])
            src.append(bytes([s])*(end-start))
        start = end
    return b''.join(chunks), np.frombuffer(b''.join(src), dtype=np.uint8)


def streams(texts):
    for scale in (0, 32, 128, 512):
        for first in (0, 1):
            yield f"{scale}-{'AB'[first]}", build_stream(texts, scale, first)


def inputs(raw):
    assert len(raw) % te.T == 0
    arr = torch.frombuffer(bytearray(b'\n'+raw), dtype=torch.uint8).long()
    return arr.unfold(0, te.T+1, te.T)


def load_net(source, name, phase):
    file = source / f'{name}-{phase}.pt'
    state = torch.load(file, weights_only=True, map_location='cpu')
    assert state['step'] == {'A':1536, 'B':3584}[phase]
    net = te.Model(*FAMILIES[name]).eval()
    net.load_state_dict(state['model'])
    return net


@torch.inference_mode()
def predict(net, raw):
    # No BOS inserted at switches, and the first input in a new block is the
    # final observed byte of the previous block (as in training).
    parts = []
    for seq in inputs(raw).split(32):
        logits, _ = net(seq[:, :-1])
        parts.append(te.losses(logits, seq[:, 1:]).double().cpu())
    scores = torch.cat(parts).numpy() / math.log(2)
    assert len(scores) == len(raw) and np.isfinite(scores).all()
    return scores


def filter_prior(cost, switch=1/256):
    """Probability of branch B before each target. cost[t] is known only after prediction."""
    assert 0 < switch < .5
    ratio = np.exp2(np.clip(cost[:, 1]-cost[:, 0], -500., 500.))
    result = np.empty(len(ratio))
    prior = .5
    for i, odds in enumerate(ratio.tolist()):
        result[i] = prior
        posterior = prior / (prior + (1-prior)*odds)
        prior = switch + (1-2*switch)*posterior
    return result


def window_choice(cost, width=16):
    delta = cost[:, 0] - cost[:, 1]
    prefix = np.r_[0., delta.cumsum()[:-1]]
    return (prefix > np.r_[np.zeros(width), prefix][:len(delta)]).astype(float)


def mix_loss(cost, w):
    # Mix next-byte distributions before scoring the observed byte.
    least = cost.min(axis=1)
    p = np.exp2(least[:, None] - cost)
    return least - np.log2((1-w)*p[:, 0] + w*p[:, 1])


def ages(labels):
    idx = np.arange(len(labels))
    starts = np.r_[True, np.diff(labels) != 0]
    return idx - np.maximum.accumulate(np.where(starts, idx, 0))


def mean(arr):
    return float(arr.mean()) if len(arr) else None


def assess(cost, labels):
    assert cost.shape == (len(labels), 2) and np.isfinite(cost).all()
    w = filter_prior(cost)
    choices = {'window':window_choice(cost), 'hard':(w > .5).astype(float)}
    losses = dict(old=cost[:, 0], final=cost[:, 1], half=mix_loss(cost, .5))
    for key, choice in choices.items():
        losses[key] = cost[np.arange(len(labels)), choice.astype(int)]
    losses['filter'] = mix_loss(cost, w)
    # The diagnostic below is the first operation that uses labels.
    losses['source'] = cost[np.arange(len(labels)), labels]
    scores = {k:dict(A=mean(v[labels == 0]), B=mean(v[labels == 1]), all=mean(v))
              for k, v in losses.items()}
    age = ages(labels)
    switches = np.flatnonzero(age == 0)[1:]
    traffic = {}
    for key, choice in choices.items():
        changed = np.r_[False, np.diff(choice) != 0]
        match = choice == labels
        bins = []
        for low, high in [(0,1), (1,4), (4,8), (8,16), (16,32), (32,len(labels))]:
            mask = (age >= low) & (age < high) & (np.arange(len(labels)) >=
                    (switches[0] if len(switches) else len(labels)))
            bins.append(dict(start=low, n=int(mask.sum()), correct=mean(match[mask])))
        traffic[key] = dict(match=mean(match), within=int(sum(changed & (age > 0))),
                            changes=int(changed.sum()), by_age=bins)
    return dict(n=len(labels), switches=len(switches), scores=scores, traffic=traffic)


def gate(rows):
    for order in 'AB':
        s = rows['512-'+order]['scores']
        if s['half']['all'] - s['filter']['all'] < .05:
            return False
        if any(s['filter'][k] - s['source'][k] > .15 for k in 'AB'):
            return False
    return True


def experiment(source, out, verify):
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    texts = fresh_texts()
    out.mkdir(exist_ok=True, parents=True)
    result = dict(text_hashes=[te.digest(x) for x in texts], families={})
    checksums = {line.split()[1]:line.split()[0] for line in
                 (source/'SHA256SUMS').read_text().splitlines()}
    for name in FAMILIES:
        for phase in 'AB':
            file = f'{name}-{phase}.pt'
            assert te.digest((source/file).read_bytes()) == checksums[file]
        nets = [load_net(source, name, phase) for phase in 'AB']
        rows = {}
        for key, (raw, labels) in streams(texts):
            cost = np.stack([predict(m, raw) for m in nets], axis=1)
            file = out/f'{name}-{key}.npy'
            if verify:
                np.testing.assert_array_equal(cost, np.load(file))
            else:
                np.save(file, cost)
            rows[key] = dict(assess(cost, labels), stream=te.digest(raw))
            print(name, key, 'filter', rows[key]['scores']['filter']['all'], flush=True)
        result['families'][name] = dict(rows=rows, passed=gate(rows),
                                        models=[te.model_hash(m) for m in nets])
    if verify:
        assert result == json.loads((out/'summary.json').read_text())
    else:
        te.save_json(out, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['run', 'verify', 'page'])
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    if a.action == 'page':
        from path_page import render
        render(a.out)
    else:
        experiment(a.source, a.out, a.action == 'verify')
