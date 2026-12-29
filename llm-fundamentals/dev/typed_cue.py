"""F147: thin the digit and distinguish a decoy by alphabet. Qualify levels separately."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from crossed_run import amp, optimizer, save, store, update
from tiny_experts import digest, model_hash
import rare_cue as base

DEV = Path(__file__).resolve().parent
SPEC = DEV.parent/'tasks/00135-typed-cue.json'
TASKS = ('1', 'typed', '128', '16')
PILOT, PROBE = 1470, 147900
STARTS, HELD = (1471, 1472), 147999


def cases(task, seed):
    held = seed in (PROBE, HELD)
    data = base.cases('decoy' if task == 'typed' else task, seed, False, held=held)
    if task == 'typed':
        # Block is one-based, so 128*block begins the next block.
        for group, block in zip(data.x, data.block):
            distractor = group[:, 128*block:128*(block+1)]
            distractor[distractor < 56] += ord('a')-ord('0')
    return data


def paired_changes(clean, typed):
    x = typed.x
    changed = x != clean.x
    if not (np.array_equal(clean.y, typed.y) and np.array_equal(clean.block, typed.block)
            and np.all(changed.sum(-1) == 1) and np.all(changed == changed[:, :1])
            and np.all(x[changed].reshape(-1, 8) == 97+typed.decoy[:, None])
            and np.all(changed.argmax(-1)//128 == typed.block[:, None])):
        raise ValueError('typed task changed more than the designated symbol')
    return len(x)*8


def sources():
    return {**base.sources(), **{name:digest((DEV/name).read_bytes()) for name in
                                 ('typed_cue.py', 'typed_cue_verify.py', 'rare_cue_verify.py')}}


def fixtures():
    signatures, observations = {}, {}
    pairs = total = 0
    for seed in (PILOT, *STARTS, PROBE, HELD):
        pairs += paired_changes(cases('1', seed), cases('typed', seed))
    observations['pair mismatch', 'one versus typed'] = (0, pairs)
    for task in TASKS:
        seen = set()
        for seed in (PILOT, *STARTS, PROBE, HELD):
            data = cases(task, seed)
            suffixes = {row.tobytes() for row in data.x[:, 0, -640:]}
            if len(suffixes) != len(data.x) or seen.intersection(suffixes):
                raise ValueError('overlapping train or held suffixes')
            seen.update(suffixes)
            signatures[f'{task}-{seed}'] = data.identity()
            if not np.array_equal(base.read_first(data.x), data.y):
                raise ValueError('corrupt labels')
            if seed in (PROBE, HELD):
                for k, v in base.check_inputs(data, task).items():
                    if observations.setdefault(k, v) != v:
                        raise ValueError('mismatched control')
            else:
                total += len(data.x)
    observations['leaks', 'training and held'] = (0, total)
    return signatures, observations


@torch.no_grad()
def erasure():
    local, cross = [base.reader(arm, 1470).cuda() for arm in ('Local', 'Cross')]
    n = 0
    for task in TASKS:
        for seed in (PROBE, HELD):
            data = cases(task, seed)
            for group in data.x[::64]:
                x = torch.tensor(group, device='cuda', dtype=torch.long)
                with amp():
                    a = base.digit_logits(local(x, last=True))
                    b = base.digit_logits(cross(x, last=True, erase=True))
                if not (torch.equal(a, b) and (a == a[:1]).all()):
                    raise ValueError('remote leak')
                n += 2
    return n


def fit(folder, setup, task, arm, seed, probe):
    stem = f'{task}-{arm}-{seed}'
    train = cases(task, seed)
    test = cases(task, probe)
    for key, data in ((seed, train), (probe, test)):
        if setup['inputs'][f'{task}-{key}'] != data.identity():
            raise ValueError('changed cases')
    model = base.reader(arm, seed)
    metadata = dict(arm=arm, task=task, seed=seed, probe=probe,
                    initial_hash=model_hash(model), inputs=train.identity(), held=test.identity(),
                    params=sum(p.numel() for p in model.parameters()), work=base.work(arm),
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
    metadata['initial'] = base.evaluate(model, probe_x, test)
    history = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step, (group, labels) in enumerate(zip(x, y), 1):
        opt.zero_grad(set_to_none=True)
        with amp():
            logits = base.digit_logits(model(group, last=True))
            loss = F.cross_entropy(logits.float(), labels)
        norm = update(model, opt, loss)
        if not math.isfinite(float(norm)):
            raise FloatingPointError((stem, step))
        if step % 40 == 0:
            history.append(dict(step=step, loss=float(loss.detach()), norm=float(norm)))
    torch.cuda.synchronize()
    metadata.update(seconds=time.perf_counter()-start, history=history)
    metadata['final'] = base.evaluate(model, probe_x, test)
    if arm == 'Cross':
        metadata['erased'] = base.evaluate(model, probe_x, test, erase=True)
    print(stem, round(metadata['seconds'], 2), 'seconds', metadata['final']['groups'])
    store(folder, stem, metadata, model)
    return metadata


def preflight(folder):
    from test_crossed import checks
    folder.mkdir(parents=True, exist_ok=True)
    signatures, observations = fixtures()
    p, a = checks()
    observations['max error', 'projection'] = max(p), len(p)
    observations['max error', 'attention'] = max(a), len(a)
    sample = cases('typed', HELD).x[0]
    influence = {arm:base.causality(arm, sample) for arm in base.ARMS}
    observations['future influence', 'GPU'] = max(influence.values()), len(influence)
    changed = sum(len({model_hash(base.reader(arm,s)) for arm in base.ARMS[1:]}) != 1
                  for s in STARTS)
    observations['changed weights', 'packed starts'] = changed, len(STARTS)
    observations['within-set change', 'Local and erased Cross'] = 0, erasure()
    if max(p+a) > 1e-8 or max(influence.values()) > 1e-5 or changed:
        raise ValueError('numerical prerequisite failed')
    setup = dict(spec_sha256=digest(SPEC.read_bytes()), sources=sources(), inputs=signatures,
                 torch=torch.__version__, gpu=torch.cuda.get_device_name(), numpy=np.__version__,
                 influence=influence, eligible=[], pilot={})
    for task in TASKS:
        row = fit(folder, setup, task, 'Dense', PILOT, PROBE)
        groups = row['final']['groups']
        setup['pilot'][task] = groups
        if base.acquired(groups):
            setup['eligible'].append(task)
        else:
            print('Exclude', task, 'from the comparison')
    setup['observations'] = [dict(metric=k, group=g, value=v, count=n)
                             for (k,g),(v,n) in observations.items()]
    save(folder/'pilot.json', setup)


def validate(folder):
    sys.path.insert(0, str(DEV.parents[1]))
    from research_lab.preflight import Requirement, assess
    spec = json.loads(SPEC.read_text())
    setup = json.loads((folder/'setup.json').read_text())
    checks = [Requirement(**r) for k in ['input','control','measurement'] for r in spec[k]]
    values = {(r['metric'],r['group']):(r['value'],r['count']) for r in setup['observations']}
    eligible = [t for t in TASKS if base.acquired(setup['pilot'][t])]
    if not (setup['spec_sha256'] == digest(SPEC.read_bytes()) and setup['sources'] == sources()
            and setup['gpu'] == torch.cuda.get_device_name() and setup['torch'] == torch.__version__
            and setup['numpy'] == np.__version__ and eligible and eligible == setup['eligible']
            and assess(spec['claim'], checks, values)['passed']):
        raise RuntimeError('setup rejected')
    return setup


def run(folder):
    setup = validate(folder)
    qualified = []
    for task in setup['eligible']:
        for seed in STARTS:
            row = fit(folder, setup, task, 'Dense', seed, HELD)
            if not base.acquired(row['final']['groups']):
                print('Stopping level', task, 'after Dense miss at', seed)
                break
        else:
            qualified.append(task)
    for seed in STARTS:
        for arm in (base.ARMS[1:] if seed == STARTS[0] else base.ARMS[:0:-1]):
            for task in qualified:
                fit(folder, setup, task, arm, seed, HELD)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['preflight','run'])
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        (preflight if args.action == 'preflight' else run)(args.folder)
