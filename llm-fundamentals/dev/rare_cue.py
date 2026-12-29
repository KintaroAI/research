"""F145: match eight histories at a time and change only their remote answer."""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from crossed import Reader, BLOCK, cost
from crossed_run import amp, optimizer, save, store, update
from tiny_experts import digest, model_hash

DEV = Path(__file__).resolve().parent
SPEC = DEV.parent/'tasks/00133-rare-cue.json'
TASKS = ('decoy', '1', '16', '128')
BLOCKS = (1, 5, 9)  # One-based.
ARMS = ('Dense', 'Exact', 'Local', 'Cross')
STARTS = (1451, 1452)
HELD = 145999
T = 2048


@dataclass
class Cases:
    x: np.ndarray
    y: np.ndarray
    block: np.ndarray
    decoy: np.ndarray | None

    def identity(self):
        return digest(self.x.tobytes()+self.y.tobytes())


def cases(task, seed, centered, *, held):
    """Use the same filler, nuisance draws and answer order across cue lengths."""
    n = 192 if held else 960 if centered else 480
    g = np.random.default_rng(seed if held else 145000+seed)
    x = g.integers(65, 91, (n, 1, T), dtype=np.uint8).repeat(8, axis=1)
    x[:, :, -1] = ord('?')
    offsets = g.random((2, n))
    if held:
        block = np.repeat(BLOCKS, 64)
        labels = np.tile(np.arange(8), (n, 1))
        decoy = np.concatenate([g.permutation(np.tile(np.arange(8), 8)) for _ in BLOCKS])
    else:
        block = g.permutation(np.tile(BLOCKS, n//3))
        labels = np.stack([g.permutation(8) for _ in range(n)])
        decoy = g.integers(8, size=n)
    width = 1 if task == 'decoy' else int(task)
    start = (block-1)*BLOCK
    pos = start+((BLOCK-width)//2 if centered else (offsets[0]*(BLOCK+1-width)).astype(int))
    other = start+BLOCK+((BLOCK-1)//2 if centered else (offsets[1]*BLOCK).astype(int))
    for i, j in enumerate(pos):
        x[i, :, j:j+width] = labels[i, :, None]+48
        if task == 'decoy':
            x[i, :, other[i]] = decoy[i]+48
    return Cases(x, labels, block, decoy if task == 'decoy' else None)


def reader(arm, seed):
    torch.manual_seed(seed)
    model = Reader('Cross' if arm == 'Exact' else arm)
    if arm == 'Exact':
        model.kind = 'dense'
    return model


def work(arm):
    counts = cost('Cross' if arm == 'Exact' else arm, T)
    if arm == 'Exact':
        dense = cost('Dense', T)
        for key in ('causal_slots', 'attention_macs', 'rectangle_per_head'):
            counts[key] = dense[key]
    counts['output_macs'] = 256*256  # The readout executes at the final byte only.
    return counts


def score(prediction, data):
    if prediction.shape != data.y.shape or not np.isin(prediction, np.arange(8)).all():
        raise ValueError('bad prediction')
    hits = prediction == data.y
    groups = []
    for block in BLOCKS:
        rows = data.block == block
        entry = dict(block=block, correct=int(hits[rows].sum()), count=hits[rows].size)
        if data.decoy is not None:
            conflict = rows[:, None] & (data.y != data.decoy[:, None])
            copies = prediction == data.decoy[:, None]
            entry.update(conflicts=int(conflict.sum()), recovered=int(hits[conflict].sum()),
                         copied=int(copies[conflict].sum()))
        groups.append(entry)
    return dict(groups=groups, predictions=prediction.tolist())


def acquired(groups):
    return all(g['correct'] >= .9*g['count'] and
               ('conflicts' not in g or g['recovered'] >= .9*g['conflicts']) for g in groups)


def read_first(x):
    position = ((x >= 48) & (x < 56)).argmax(-1, keepdims=True)
    return np.take_along_axis(x, position, -1).squeeze(-1).astype(int)-48


def digit_logits(logits):
    return logits[..., 48:56]


def check_inputs(data, task):
    """Feed raw byte answers through the eight-logit slice and scorer."""
    x, y = data.x, data.y
    if not (np.all(x[:, :, -640:] == x[:, :1, -640:]) and
            np.all(x[:, :, -1] == 63) and np.all(np.sort(y) == np.arange(8))):
        raise ValueError('unbalanced labels, changed suffix or wrong query')
    if data.decoy is not None:
        for block in BLOCKS:
            if not np.all(np.bincount(data.decoy[data.block == block], minlength=8) == 8):
                raise ValueError('decoy imbalance')

    def through(answer):
        tokens = torch.from_numpy(answer.astype(np.int64))+48
        votes = F.one_hot(tokens, 256)
        return score(digit_logits(votes).argmax(-1).numpy(), data)['groups']

    oracle = through(read_first(x))
    changed = x.copy()
    for i, block in enumerate(data.block):
        digits = changed[i, :, (block-1)*BLOCK:block*BLOCK]
        keep = digits < 56
        digits[keep] = 48+(digits[keep]-48+1)%8
    rotated = through(read_first(changed))
    suffix = through(x[:, :, -2] % 8)
    if data.decoy is not None:
        copy = through(np.broadcast_to(data.decoy[:, None], y.shape))
    results = {}
    for i, block in enumerate(BLOCKS):
        name = f'{task} block {block}'
        for metric, groups, expected in (('first digit', oracle, 512), ('rotated', rotated, 0),
                                         ('suffix ceiling', suffix, 64)):
            row = groups[i]
            if row['correct'] != expected or row['count'] != 512:
                raise ValueError((metric, row))
            results[metric, name] = row['correct']/512, 512
        if data.decoy is not None:
            if copy[i]['recovered'] or copy[i]['conflicts'] != 448 or copy[i]['copied'] != 448:
                raise ValueError('bad copy control')
            results['copy conflict', name] = 0, 448
    return results


@torch.no_grad()
def causality(arm, sample):
    model = reader(arm, 1450).cuda()
    x = torch.as_tensor(sample, device='cuda', dtype=torch.long)
    cuts = x.new_tensor([1, 127, 128, 129, 512, 1024, 1408, 2047])
    before = torch.arange(T, device=x.device) < cuts[:, None]
    with amp():
        out = model(x)
        changed = model(torch.where(before, x, 255-x))
    if torch.equal(out[~before], changed[~before]):
        raise ValueError('ineffective suffix edit')
    return float((out[before]-changed[before]).abs().max())


def inputs(centered, pilot_seed, probe):
    observations, signatures = {}, {}
    collisions = count = 0
    for task in TASKS:
        seen = set()
        for seed in (pilot_seed, *STARTS, probe, HELD):
            held = seed in (probe, HELD)
            data = cases(task, seed, centered, held=held)
            signatures[f'{task}-{seed}'] = data.identity()
            suffixes = {row.tobytes() for row in data.x[:, 0, -640:]}
            collisions += len(data.x) - len(suffixes) + len(seen & suffixes)
            seen.update(suffixes)
            if held:
                for key, value in check_inputs(data, task).items():
                    if observations.setdefault(key, value) != value:
                        raise ValueError('probe disagreement')
            else:
                count += len(data.x)
                if not np.array_equal(read_first(data.x), data.y):
                    raise ValueError('corrupt training labels')
    if collisions:
        raise ValueError('repeated training or held input')
    observations['leaks', 'training and held'] = collisions, count
    return observations, signatures


def sources():
    return {name:digest((DEV/name).read_bytes()) for name in (
        'crossed.py', 'crossed_run.py', 'rare_cue.py', 'test_crossed.py', 'tiny_experts.py')}


@torch.no_grad()
def evaluate(model, x, data, *, erase=False):
    with amp():
        logits = torch.stack([digit_logits(model(group, last=True, erase=erase)) for group in x])
    if not torch.isfinite(logits).all():
        raise FloatingPointError('bad logits')
    if model.kind == 'local' or erase:
        if not (logits == logits[:, :1]).all():
            raise ValueError('remote information leaked through local path')
    return score(logits.argmax(-1).cpu().numpy(), data)


def fit(folder, setup, task, arm, seed, probe):
    stem = f'{task}-{arm}-{seed}'
    centered = setup['centered']
    train = cases(task, seed, centered, held=False)
    test = cases(task, probe, centered, held=True)
    for key, data in ((seed, train), (probe, test)):
        if setup['inputs'][f'{task}-{key}'] != data.identity():
            raise ValueError('changed cases')
    model = reader(arm, seed)
    metadata = dict(arm=arm, task=task, seed=seed, probe=probe, centered=centered,
                    initial_hash=model_hash(model), inputs=train.identity(), held=test.identity(),
                    params=sum(p.numel() for p in model.parameters()), work=work(arm),
                    steps=len(train.x), sources=setup['sources'])
    if (folder/(stem+'.json')).exists():
        old = json.loads((folder/(stem+'.json')).read_text())
        if not (folder/(stem+'.pt')).is_file() or any(old[k] != v for k, v in metadata.items()):
            raise ValueError('incompatible previous run')
        print('Preserving', stem)
        return old
    model = model.cuda()
    opt = optimizer(model, .001)
    x, y, probe_x = [torch.as_tensor(a, device='cuda', dtype=torch.long)
                     for a in (train.x, train.y, test.x)]
    metadata['initial'] = evaluate(model, probe_x, test)
    history = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step, (group, labels) in enumerate(zip(x, y), 1):
        opt.zero_grad(set_to_none=True)
        with amp():
            logits = digit_logits(model(group, last=True))
            loss = F.cross_entropy(logits.float(), labels)
        norm = update(model, opt, loss)
        if not math.isfinite(float(norm)):
            raise FloatingPointError((stem, step))
        if step % 40 == 0:
            history.append(dict(step=step, loss=float(loss.detach()), norm=float(norm)))
    torch.cuda.synchronize()
    metadata.update(seconds=time.perf_counter()-start, history=history)
    metadata['final'] = evaluate(model, probe_x, test)
    if arm == 'Cross':
        metadata['erased'] = evaluate(model, probe_x, test, erase=True)
    print(stem, round(metadata['seconds'], 2), 'seconds', metadata['final']['groups'])
    store(folder, stem, metadata, model)
    return metadata


def pilot(folder, centered, seed, probe):
    from test_crossed import checks
    observations, signatures = inputs(centered, seed, probe)
    p, a = checks()
    observations['max error', 'projection'] = max(p), len(p)
    observations['max error', 'attention'] = max(a), len(a)
    sample = cases('decoy', HELD, centered, held=True).x[0]
    influence = {arm:causality(arm, sample) for arm in ARMS}
    observations['future influence', 'GPU'] = max(influence.values()), len(influence)
    changed = sum(len({model_hash(reader(arm, s)) for arm in ARMS[1:]}) != 1 for s in STARTS)
    observations['changed weights', 'packed starts'] = changed, len(STARTS)
    if max(p+a) > 1e-8 or max(influence.values()) > 1e-5 or changed:
        raise ValueError('numerical prerequisite failed')
    setup = dict(spec_sha256=digest(SPEC.read_bytes()), centered=centered, pilot=seed, probe=probe,
                 sources=sources(), inputs=signatures, influence=influence,
                 torch=torch.__version__, numpy=np.__version__, gpu=torch.cuda.get_device_name())
    passed = True
    for task in TASKS:
        row = fit(folder, setup, task, 'Dense', seed, probe)
        for entry in row['final']['groups']:
            name = f"{task} block {entry['block']}"
            observations['Dense accuracy', name] = entry['correct']/512, 512
            if task == 'decoy':
                observations['Dense conflicts', name] = entry['recovered']/448, 448
        if not acquired(row['final']['groups']):
            passed = False
            print('Dense gate missed', seed, task)
            break
    setup.update(passed=passed, observations=[
        dict(metric=k, group=g, value=v, count=n) for (k, g), (v, n) in observations.items()])
    save(folder/f'pilot-{seed}.json', setup)
    return setup


def validate(folder):
    sys.path.insert(0, str(DEV.parents[1]))
    from research_lab.preflight import Requirement, assess
    setup = json.loads((folder/'setup.json').read_text())
    spec = json.loads(SPEC.read_text())
    requirements = [Requirement(**r) for k in ['input', 'control', 'measurement'] for r in spec[k]]
    observed = {(r['metric'], r['group']):(r['value'], r['count']) for r in setup['observations']}
    if not (setup['spec_sha256'] == digest(SPEC.read_bytes())
            and setup['sources'] == sources() and setup['gpu'] == torch.cuda.get_device_name()
            and setup['torch'] == torch.__version__ and setup['numpy'] == np.__version__
            and setup['passed'] and assess(spec['claim'], requirements, observed)['passed']):
        raise RuntimeError('invalid setup')
    return setup


def run(folder):
    setup = validate(folder)
    for seed in STARTS:
        for task in TASKS:
            row = fit(folder, setup, task, 'Dense', seed, HELD)
            if not acquired(row['final']['groups']):
                raise RuntimeError(f'Dense gate missed at {seed} on {task}')
    for seed in STARTS:
        for arm in (ARMS[1:] if seed == STARTS[0] else ARMS[:0:-1]):
            for task in TASKS:
                fit(folder, setup, task, arm, seed, HELD)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('preflight', 'run'))
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        if args.stage == 'run':
            return run(args.folder)
        args.folder.mkdir(parents=True, exist_ok=True)
        setup = pilot(args.folder, False, 1450, 145900)
        if not setup['passed']:
            setup = pilot(args.folder, True, 1453, 145903)
        save(args.folder/'setup.json', setup)
        validate(args.folder)
        print('Setup passed', setup['pilot'], len(setup['observations']), 'gates')


if __name__ == '__main__':
    main()
