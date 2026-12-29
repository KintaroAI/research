"""Run the registered F143 text, long-distance and scaling measurements."""
import argparse
import json
import math
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from crossed import ARMS, Reader, Projection, cost
from tiny_experts import story_bytes, digest

SPEC = Path(__file__).resolve().parents[1]/'tasks/00131-crossed.json'
SEEDS = (1431, 1432)
B, T, STEPS, EVAL = 8, 2048, 1200, 256
CUE = (0, 4, 8)


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def batch(raw):
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).unfold(0, T+1, T)


def text_data():
    raw = story_bytes('data00')[:T*EVAL+1]
    held = batch(raw)
    train = batch(story_bytes('data02'))
    draws = {}
    for seed in SEEDS:
        rng = torch.Generator().manual_seed(seed)
        draws[seed] = train[torch.randperm(len(train), generator=rng)[:B*STEPS]]
    return draws, held, raw


def bigram(train, held):
    def pairs(x):
        return x[:, :-1].numpy().astype(np.int32)*256 + x[:, 1:].numpy()
    p = np.bincount(pairs(train).ravel(), minlength=65536).reshape(256, 256)+.5
    return float(-np.log2((p/p.sum(1, keepdims=True)).ravel()[pairs(held)]).mean())


def cue_test():
    raw = np.random.default_rng(143999).integers(65, 91, (3, 64, T), dtype=np.uint8)
    x = np.repeat(raw[:, :, None], 8, axis=2)
    for s, m in enumerate(CUE):
        x[s, :, :, 128*m:128*m+128] = 48 + np.arange(8)[:, None]
    return torch.from_numpy(x)


def make_model(arm, seed):
    torch.manual_seed(seed)
    return Reader(arm).cuda()


def amp():
    return torch.autocast('cuda', dtype=torch.bfloat16)


@torch.no_grad()
def future_influence(arm):
    model = make_model(arm, 143)
    x = torch.randint(256, (1, T), device='cuda')
    differences = []
    with amp():
        reference = model(x)
        for cut in (1, 127, 128, 129, 1009, 2047):
            changed = x.clone()
            changed[:, cut:] = (changed[:, cut:]+71)%256
            y = model(changed)
            differences.append(float((reference[:, :cut]-y[:, :cut]).abs().max()))
    return max(differences)


def preflight(out):
    from test_crossed import checks
    out.mkdir(parents=True, exist_ok=True)
    projection, attention = checks()
    observations = []

    def observe(metric, group, value, count):
        observations.append(dict(metric=metric, group=group, value=value, count=count))

    train, held, raw = text_data()
    decoded = held[:, 1:].contiguous().numpy().tobytes()
    errors = sum(x != y for x, y in zip(decoded, raw[1:]))
    errors += int((held[:, :-1].contiguous().numpy().tobytes() != raw[:-1]))
    observe('byte errors', 'roundtrip', errors, len(decoded))
    seen = {digest(row.numpy().tobytes()) for ids in train.values() for row in ids[:, 1:]}
    observe('overlapping targets', 'held',
            sum(digest(row.numpy().tobytes()) in seen for row in held[:, 1:]), len(held))
    cue = cue_test()
    # All eight answers share a suffix longer than the entire local receptive field.
    assert (cue[..., -640:] == cue[:, :, :1, -640:]).all()
    oracle = torch.stack([xx[..., 128*m] for xx, m in zip(cue, CUE)]).long()-48
    labels = torch.arange(8).expand_as(oracle)
    observe('accuracy', 'read cue', float((labels == oracle).float().mean()), labels.numel())
    observe('accuracy', 'suffix', float((labels == 0).float().mean()), labels.numel())
    observe('max error', 'projection', max(projection), len(projection))
    observe('max error', 'attention', max(attention), len(attention))
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        influence = {a:future_influence(a) for a in ARMS}
    observe('future influence', 'GPU', max(influence.values()), len(influence))
    result = dict(spec_sha256=digest(SPEC.read_bytes()), observations=observations,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  python=platform.python_version(), influence=influence,
                  held_sha=digest(raw), draws={s:digest(x.numpy().tobytes()) for s,x in train.items()},
                  bigram={s:bigram(x, held) for s,x in train.items()})
    save(out/'setup.json', result)
    print(json.dumps(result, indent=2))


def loss(model, batch):
    x, y = batch[:, :-1], batch[:, 1:]
    z = model(x)
    return F.cross_entropy(z.float().flatten(0, 1), y.flatten())


@torch.no_grad()
def evaluate(model, held, erase=False):
    bits = []
    with amp():
        for block in held.split(B):
            z = model(block[:, :-1], erase=erase)
            ce = F.cross_entropy(z.float().flatten(0, 1), block[:, 1:].flatten(), reduction='none')
            bits.append(ce.view(B, T))
    bpb = torch.cat(bits).double()/math.log(2)
    return dict(bpb=float(bpb.mean()), edge=float(bpb.view(-1, 128)[:, :16].mean()))


def optimizer(model, lr):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.05, betas=(.9, .95), fused=True)


def update(model, opt, value):
    value.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    opt.step()
    return norm


def record(arm, seed, model):
    return dict(arm=arm, seed=seed, params=sum(w.numel() for w in model.parameters()))


def store(out, stem, info, model):
    tmp = out/(stem+'.partial')
    torch.save(model.state_dict(), tmp)
    tmp.replace(out/(stem+'.pt'))
    save(out/(stem+'.json'), info)


def train(out):
    train, held, raw = text_data()
    setup = json.loads((out/'setup.json').read_text())
    if setup['held_sha'] != digest(raw):
        raise ValueError('test data changed')
    held = held.cuda().long()
    for seed in SEEDS:
        if setup['draws'][str(seed)] != digest(train[seed].numpy().tobytes()):
            raise ValueError('training data changed')
        batches = train[seed].cuda().long().view(STEPS, B, T+1)
        for arm in (ARMS if seed == SEEDS[0] else ARMS[::-1]):
            stem = f'text-{arm}-{seed}'
            if (out/(stem+'.json')).exists():
                print('Preserving', stem)
                continue
            model = make_model(arm, seed)
            opt = optimizer(model, .002)
            info = record(arm, seed, model)
            info['history'] = [dict(step=0, **evaluate(model, held))]
            start = time.monotonic()
            for step, block in enumerate(batches, 1):
                scale = step/60 if step <= 60 else .55+.45*math.cos(math.pi*(step-60)/(STEPS-60))
                opt.param_groups[0]['lr'] = .002*scale
                opt.zero_grad(set_to_none=True)
                with amp():
                    value = loss(model, block)
                norm = update(model, opt, value)
                if not math.isfinite(float(norm)):
                    raise FloatingPointError((stem, step))
                if step in (100, 400, STEPS):
                    r = dict(step=step, **evaluate(model, held))
                    info['history'].append(r)
                    print(stem, r, round(time.monotonic()-start, 2), 'seconds')
                    if step == 400 and info['history'][0]['bpb']-r['bpb'] < .5:
                        raise RuntimeError('quality floor missed '+stem)
            if arm == 'Cross':
                info['erased'] = evaluate(model, held, erase=True)
            info['seconds'] = time.monotonic()-start
            store(out, stem, info, model)
            del model, opt


def require_setup(out):
    from sys import path
    path.insert(0, str(SPEC.parents[2]))
    from research_lab.preflight import Requirement, assess
    setup = json.loads((out/'setup.json').read_text())
    spec = json.loads(SPEC.read_text())
    requirements = [Requirement(**r) for k in ['input', 'control', 'measurement'] for r in spec[k]]
    observed = {(r['metric'], r['group']):(r['value'], r['count']) for r in setup['observations']}
    if not (setup['spec_sha256'] == digest(SPEC.read_bytes())
            and setup['gpu'] == torch.cuda.get_device_name()
            and assess(spec['claim'], requirements, observed)['passed']):
        raise RuntimeError('invalid setup')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['preflight', 'train', 'cue', 'time'])
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if args.action == 'preflight':
        return preflight(args.out)
    require_setup(args.out)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        if args.action == 'train':
            train(args.out)
        elif args.action == 'cue':
            cue(args.out)
        else:
            timing(args.out)


if __name__ == '__main__':
    main()
