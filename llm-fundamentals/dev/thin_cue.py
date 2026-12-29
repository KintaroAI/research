"""F150: matched direct and staged practice with singleton-only evaluation."""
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

from crossed_run import amp, optimizer, save, update
from tiny_experts import digest, model_hash
import rare_cue as base

DEV = Path(__file__).resolve().parent
SPEC = DEV.parent/'tasks/00138-thin-cue.json'
SCHEDULES = {'Direct':(1, 1, 1, 1, 1), 'Thin':(128, 16, 1, 1, 1)}
MAIN = (1471, 1472)
PILOT, PILOT_PROBE, MAIN_PROBE = 1470, 150900, 150999
CHUNK = 480

# F147 setup.json (inputs) and 128-{Dense,Cross}-{1471,1472}.json (initial_hash).
FIRST = {
    (1471, 1): '29bc5c27182fd560568b2f83c2df2984285e1fbc1f07ee4b875905a4722fe8a6',
    (1471, 128): 'cfdf7140b4f1bde82728c1a0bcdb6b2fc2f23c483722fc108ca49650533402b9',
    (1472, 1): '6ebcc4ec3a73abbd642ecf8871cce0fe1cc6516efc1317d6cbbb0d35caeec9e7',
    (1472, 128): 'c4dd992a5ab0f26044d2e994e27f6d83aae56768c874c34bea30184295b1ec49',
}
INITIAL = {
    (1471, 'Dense'): '07475d47e43d0fc596d932f2532175d62b0025343e509cd9ac0622734d4c10da',
    (1471, 'Cross'): 'aadc100ef33c515be96644e46255f43ca6eac4f1977b7be574089c7f422a33b4',
    (1472, 'Dense'): 'f58362804e9b943adaa0e73feb6a3367e090a17cf0ae45a9866d903bf06715a2',
    (1472, 'Cross'): 'e51213419dbf2be0cbae3ab44ca6125c4582cd417e2b0f76fc028d71d21755c7',
}


def sources():
    return {**base.sources(), **{name:digest((DEV/name).read_bytes()) for name in
                                 ('thin_cue.py', 'thin_cue_verify.py', 'rare_cue_verify.py')}}


def chunk(schedule, seed, j):
    width = SCHEDULES[schedule][j]
    return base.cases(str(width), seed+10000*j, False, held=False)


def probe(seed):
    return base.cases('1', seed, seed == 145903, held=True)


def check_chunk(data, width):
    if (len(data.x) != CHUNK or not np.all(np.sort(data.y) == np.arange(8))
            or not np.array_equal(np.sort(data.block), np.repeat([1,5,9],160))
            or not np.array_equal(base.read_first(data.x), data.y)):
        raise ValueError('unbalanced or corrupt chunk')
    for group, block, labels in zip(data.x, data.block, data.y):
        start = int(np.argmax(group[0] < 56))
        end = start+width
        if not (128*(block-1) <= start and end <= 128*block
                and np.all(group[:,start:end] == 48+labels[:,None])
                and np.all(group[:,:start] == group[:1,:start])
                and np.all(group[:,end:] == group[:1,end:])
                and np.count_nonzero(group[0] < 56) == width
                and group[0,-1] == 63):
            raise ValueError('cue shape or placement')


def fixtures():
    inputs, observations, starts = {}, {}, {}
    seen = set()

    def fresh(data):
        suffixes = {row.tobytes() for row in data.x[:,0,-640:]}
        if len(suffixes) != len(data.x) or seen.intersection(suffixes):
            raise ValueError('filler reused')
        seen.update(suffixes)

    for seed in (145900, 145903, 145999, 147900, 147999, PILOT_PROBE, MAIN_PROBE):
        held = probe(seed)
        fresh(held)
        if seed in (PILOT_PROBE, MAIN_PROBE):
            inputs[str(seed)] = held.identity()
            for key, value in base.check_inputs(held, '1').items():
                if observations.setdefault(key, value) != value:
                    raise ValueError('pilot and main probe controls disagree')
    phases = common = 0
    for seed in (PILOT, *MAIN):
        starts[str(seed)] = {a:model_hash(base.reader(a,seed)) for a in base.ARMS}
        if len({starts[str(seed)][a] for a in base.ARMS[1:]}) > 1:
            raise ValueError('different packed starts')
        if seed in MAIN:
            for arm in ('Dense','Cross'):
                if starts[str(seed)][arm] != INITIAL[seed,arm]:
                    raise ValueError('different F147 initialization')
        for j in range(5):
            direct, thin = [chunk(s,seed,j) for s in SCHEDULES]
            fresh(direct)
            for name, data in (('Direct',direct), ('Thin',thin)):
                width = SCHEDULES[name][j]
                check_chunk(data, width)
                signature = data.identity()
                if seed in MAIN and not j and signature != FIRST[seed,width]:
                    raise ValueError('first chunk differs from F147')
                inputs[f'{name}-{seed}-{j}'] = signature
                phases += 1
            valid = (thin.x[:,0] >= 56) & (direct.x[:,0] >= 56)
            if not (np.array_equal(direct.y, thin.y) and np.array_equal(direct.block, thin.block)
                    and np.array_equal(direct.x[:,0][valid], thin.x[:,0][valid])):
                raise ValueError('mismatched filler or label order')
            if j >= 2:
                if not np.array_equal(direct.x, thin.x):
                    raise ValueError('mismatched ending')
                common += len(direct.x)
    observations['overlap','suffixes'] = 0, len(seen)
    observations['mismatch','F147 starts'] = 0, len(FIRST)+len(INITIAL)
    observations['mismatch','phase designs'] = 0, phases
    observations['mismatch','common ending'] = 0, common
    observations['changed weights','packed starts'] = 0, len(MAIN)
    return inputs, starts, observations


@torch.no_grad()
def erasure():
    local, cross = [base.reader(arm, PILOT).cuda() for arm in ('Local','Cross')]
    n = 0
    for seed in (PILOT_PROBE, MAIN_PROBE):
        for group in probe(seed).x[::64]:
            x = torch.tensor(group, device='cuda', dtype=torch.long)
            with amp():
                a = base.digit_logits(local(x, last=True))
                b = base.digit_logits(cross(x, last=True, erase=True))
            if not (torch.equal(a, b) and (a == a[:1]).all()):
                raise ValueError('remote leak')
            n += 2
    return n


def atomic_checkpoint(path, state):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def train_chunk(model, opt, data, offset):
    x = torch.as_tensor(data.x, device='cuda', dtype=torch.long)
    y = torch.as_tensor(data.y, device='cuda', dtype=torch.long)
    history = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step, (group, labels) in enumerate(zip(x, y), offset+1):
        opt.zero_grad(set_to_none=True)
        with amp():
            logits = base.digit_logits(model(group, last=True))
            value = F.cross_entropy(logits.float(), labels)
        norm = update(model, opt, value)
        if not math.isfinite(float(norm)):
            raise FloatingPointError(step)
        if step % 40 == 0:
            history.append(dict(step=step, loss=float(value.detach()), norm=float(norm)))
    torch.cuda.synchronize()
    return time.perf_counter()-start, history


def restore(path, expected, model, opt):
    """Resume only at a fully saved phase boundary. No sampling or dropout on device."""
    if (path/'record.json').exists():
        saved = json.loads((path/'record.json').read_text())
        if len(saved['checks']) != 6 or any(saved[k] != v for k,v in expected.items()):
            raise ValueError(f'incompatible completed record {path}')
        for snapshot in saved['checks'][1:]:
            if digest((path/f"{snapshot['step']}.pt").read_bytes()) != snapshot['weights']:
                raise ValueError(f'changed checkpoint {path}')
        return saved
    if (path/'resume.pt').exists():
        state = torch.load(path/'resume.pt', map_location='cpu', weights_only=True)
        saved = state['record']
        last = saved['checks'][-1]
        checkpoint = path/f"{last['step']}.pt"
        if (any(saved[k] != v for k,v in expected.items())
                or digest(checkpoint.read_bytes()) != last['weights']):
            raise ValueError(f'incompatible resume {path}')
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        opt.load_state_dict(state['optimizer'])
        print('Resuming', path.name, last['step'])
        return saved
    return None


def fit(folder, setup, schedule, seed, arm, probe_seed):
    path = folder/f'{schedule}-{seed}-{arm}'
    path.mkdir(exist_ok=True)
    held = probe(probe_seed)
    model = base.reader(arm, seed)
    if (held.identity() != setup['inputs'][str(probe_seed)]
            or model_hash(model) != setup['starts'][str(seed)][arm]):
        raise ValueError('changed probe or initialization')
    expected = dict(arm=arm, seed=seed, schedule=schedule, copies=list(SCHEDULES[schedule]),
                    probe=probe_seed, held=held.identity(), initial_hash=model_hash(model),
                    params=sum(p.numel() for p in model.parameters()), work=base.work(arm),
                    inputs=[setup['inputs'][f'{schedule}-{seed}-{j}'] for j in range(5)],
                    sources=setup['sources'])
    model = model.cuda()
    opt = optimizer(model, .001)
    row = restore(path, expected, model, opt)
    if row and len(row['checks']) == 6:
        print('Preserving', path.name)
        return row
    x = torch.as_tensor(held.x, device='cuda', dtype=torch.long)
    if not row:
        row = dict(**expected, history=[], checks=[dict(step=0, **base.evaluate(model,x,held))])
    for j in range(len(row['checks'])-1, 5):
        data = chunk(schedule, seed, j)
        if data.identity() != row['inputs'][j]:
            raise ValueError('changed chunk')
        seconds, history = train_chunk(model, opt, data, CHUNK*j)
        row['history'].extend(history)
        step = CHUNK*(j+1)
        checkpoint = path/f'{step}.pt'
        atomic_checkpoint(checkpoint, model.state_dict())
        scores = base.evaluate(model,x,held)
        row['checks'].append(dict(step=step, weights=digest(checkpoint.read_bytes()),
                                  seconds=seconds, **scores))
        print(path.name, step, 'hits', [r['correct'] for r in scores['groups']],
              'loss', round(history[-1]['loss'],5), 'seconds', round(seconds,3))
        if j < 4:
            atomic_checkpoint(path/'resume.pt', dict(record=row, optimizer=opt.state_dict()))
    if arm == 'Cross':
        row['erased'] = base.evaluate(model,x,held,erase=True)
    save(path/'record.json', row)
    (path/'resume.pt').unlink(missing_ok=True)
    return row


def acquired(record):
    return base.acquired(record['checks'][-1]['groups'])


def preflight(folder):
    from test_crossed import checks
    folder.mkdir(parents=True, exist_ok=True)
    inputs, starts, observations = fixtures()
    p, a = checks()
    observations['max error','projection'] = max(p), len(p)
    observations['max error','attention'] = max(a), len(a)
    sample = probe(MAIN_PROBE).x[0]
    influence = {arm:base.causality(arm, sample) for arm in base.ARMS}
    observations['future influence','GPU'] = max(influence.values()), len(influence)
    observations['within-set change','Local and erased Cross'] = 0, erasure()
    if max(p+a) > 1e-8 or max(influence.values()) > 1e-5:
        raise ValueError('numerical prerequisite failed')
    setup = dict(spec_sha256=digest(SPEC.read_bytes()), sources=sources(), inputs=inputs,
                 starts=starts, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                 numpy=np.__version__, influence=influence, eligible=[], pilot={})
    for name in SCHEDULES:
        row = fit(folder, setup, name, PILOT, 'Dense', PILOT_PROBE)
        setup['pilot'][name] = row['checks'][-1]['groups']
        if acquired(row):
            setup['eligible'].append(name)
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
    eligible = [name for name in SCHEDULES if base.acquired(setup['pilot'][name])]
    if not (setup['spec_sha256'] == digest(SPEC.read_bytes()) and setup['sources'] == sources()
            and setup['gpu'] == torch.cuda.get_device_name() and setup['torch'] == torch.__version__
            and setup['numpy'] == np.__version__ and eligible and eligible == setup['eligible']
            and assess(spec['claim'], checks, values)['passed']):
        raise RuntimeError('setup rejected')
    return setup


def run(folder):
    setup = validate(folder)
    allowed = setup['eligible']
    pairs = []
    for seed in MAIN:
        for name in (allowed if seed == MAIN[0] else allowed[::-1]):
            controls = [fit(folder, setup, name, seed, arm, MAIN_PROBE) for arm in ('Dense','Exact')]
            if all(acquired(record) for record in controls):
                pairs.append((seed,name))
            else:
                print('Blocked after exact controls', seed, name)
    for seed, name in pairs:
        for arm in ('Local','Cross'):
            fit(folder, setup, name, seed, arm, MAIN_PROBE)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['preflight','run'])
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        (preflight if args.action == 'preflight' else run)(args.folder)
