"""Rebuild F150 cases and audit every acquisition check from saved weights."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from crossed import Reader
from verify_crossed import shapes, require
from rare_cue_verify import audit_work, rebuild, totals

DEV = Path(__file__).resolve().parent
STARTS = (1471, 1472)
SCHEDULES = ('Direct','Thin')
TIMES = (0,480,960,1440,1920,2400)


def data_check(setup):
    digests, seen, tests = {}, set(), {}
    for seed in (145900,145903,145999,147900,147999,150900,150999):
        held, signature = rebuild('1', seed, seed==145903, True)
        seen.update(row[-640:].tobytes() for row in held[:,0])
        if seed in (150900,150999):
            digests[str(seed)] = signature
            tests[seed] = held
            require(np.array_equal(held.min(-1), np.tile(np.arange(48,56), (192,1))),
                    'missing answer or unbalanced class')
            require(np.all(held[:,:1,-640:] == held[:,:,-640:]), 'suffix leak')
    for seed in (1470,*STARTS):
        for j in range(5):
            stream = seed+10000*j
            direct, signature = rebuild('1',stream,False,False)
            digests[f'Direct-{seed}-{j}'] = signature
            seen.update(row[-640:].tobytes() for row in direct[:,0])
            repeats = (128,16,1,1,1)[j]
            staged, signature = rebuild(str(repeats),stream,False,False)
            digests[f'Thin-{seed}-{j}'] = signature
            if repeats == 1:
                require(np.array_equal(direct, staged), 'unmatched final phase')
            else:
                require(np.array_equal(direct.min(-1), staged.min(-1)), 'mismatched labels')
                outside = (direct >= 56) & (staged >= 56)
                require(np.array_equal(direct[outside], staged[outside]), 'filler mismatch')
    require(len(seen) == 8544, 'repeated held or training suffix')
    require(digests == setup['inputs'], 'changed input or label bytes')
    return tests


def passed(groups):
    return len(groups) == 3 and all(group['correct'] >= 461 for group in groups)


def metrics(check):
    pred = np.asarray(check['predictions'])
    return dict(step=check['step'], per_digit=(pred == np.arange(8)).sum(0).tolist(),
                blocks=[g['correct'] for g in check['groups']],
                total=sum(g['correct'] for g in check['groups']), passed=passed(check['groups']))


def acquisition(curve):
    step = None
    for point in reversed(curve):
        if not point['passed']:
            break
        step = point['step']
    return step


def reader(arm, seed):
    torch.manual_seed(seed)
    model = Reader('Cross' if arm == 'Exact' else arm)
    if arm == 'Exact':
        model.kind = 'dense'
    h = sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.numpy().tobytes())
    return model, h.hexdigest()


def replay(model, inputs, data, arm, check, erase=False):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        scores = torch.stack([model(group, last=True, erase=erase)[:,48:56] for group in inputs])
    require(torch.isfinite(scores).all(), 'nonfinite scores')
    guesses = scores.float().cpu().numpy().argmax(-1)
    groups = totals(data, guesses, '1')
    require(check['predictions'] == guesses.tolist() and check['groups'] == groups,
            f'{arm} decisions or counts changed')
    if arm == 'Local' or erase:
        require((scores == scores[:,:1]).all() and all(r['correct']==64 for r in groups),
                'shortcut')


def audit_fit(folder, setup, probes, name, seed, arm):
    probe = 150900 if seed == 1470 else 150999
    data = probes[probe]
    path = folder/f'{name}-{seed}-{arm}'
    row = json.loads((path/'record.json').read_text())
    require((name, seed, arm, probe) == tuple(row[k] for k in ('schedule','seed','arm','probe')),
            'wrong fit')
    require(row['sources'] == setup['sources'] and row['held'] == setup['inputs'][str(probe)]
            and row['inputs'] == [setup['inputs'][f'{name}-{seed}-{j}'] for j in range(5)],
            'wrong source or data')
    require(row['copies'] == ([1]*5 if name=='Direct' else [128,16,1,1,1]), 'wrong schedule')
    require([r['step'] for r in row['history']] == list(range(40,2401,40))
            and all(math.isfinite(r[k]) for r in row['history'] for k in ('loss','norm')),
            'training history')
    require(tuple(c['step'] for c in row['checks']) == TIMES, 'missing or extra checkpoint')
    model, initial = reader(arm,seed)
    require(initial == row['initial_hash'] == setup['starts'][str(seed)][arm], 'wrong start')
    require(row['work'] == audit_work(arm) and row['params'] == sum(p.numel() for p in model.parameters()),
            'cost accounting')
    model.cuda().eval()
    inputs = torch.tensor(data, device='cuda', dtype=torch.long)
    for check in row['checks']:
        if check['step']:
            checkpoint = path/f"{check['step']}.pt"
            require(sha256(checkpoint.read_bytes()).hexdigest() == check['weights'], 'weights changed')
            require(0 < check['seconds'] < math.inf, 'training time')
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            require(shapes(arm) == {k:tuple(v.shape) for k,v in state.items()} and
                    all(torch.isfinite(w).all() for w in state.values()), 'invalid parameters')
            model.load_state_dict(state)
        replay(model, inputs, data, arm, check)
    curve = [metrics(check) for check in row['checks']]
    result = dict(curve=curve, sustained=acquisition(curve),
                  seconds=sum(c['seconds'] for c in row['checks'][1:]))
    if arm == 'Cross':
        replay(model, inputs, data, arm, row['erased'], True)
        result['erased'] = metrics(dict(step=2400, **row['erased']))
    print(path.name, 'totals', [c['total'] for c in curve], 'final distances',
          curve[-1]['blocks'], 'sustained from', result['sustained'])
    return result


def save_audit(path, obj):
    if path.is_file():
        require(json.loads(path.read_text()) == obj, 'audit disagrees with archive')
    else:
        path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def audit_pilot(folder, setup, probes):
    eligible = []
    curves = {}
    for name in SCHEDULES:
        run = audit_fit(folder, setup, probes, name, 1470, 'Dense')
        curves[name] = run
        final = run['curve'][-1]
        require([r['correct'] for r in setup['pilot'][name]] == final['blocks'],
                'pilot gate differs from replay')
        if final['passed']:
            eligible.append(name)
        errors = int(final['passed'] != (name in setup['eligible']))
        setup['observations'].append(dict(metric='gate errors', group=name, value=errors, count=3))
    require(eligible == setup['eligible'], 'wrong pilot selection')
    setup['observations'].append(dict(metric='eligible schedules', group='Dense',
                                      value=len(eligible), count=2))
    save_audit(folder/'pilot-scores.json', curves)
    save_audit(folder/'setup.json', setup)
    print('Eligible',eligible)


def decide(results):
    # Each results[name][seed] holds two independent controls, with Cross
    # and Local present only when both controls succeeded on that pair.
    complete, reliable, costs = {}, {}, {}
    for name in SCHEDULES:
        complete[name] = all('Cross' in results.get(name,{}).get(str(s),{}) for s in STARTS)
        reliable[name] = None
        costs[name] = []
        if not complete[name]:
            continue
        records = list(results[name].values())
        reliable[name] = all(r['Cross']['curve'][-1]['passed'] for r in records)
        for i,block in enumerate((1,5,9)):
            pair = [(r['Exact']['curve'][-1]['blocks'][i], r['Cross']['curve'][-1]['blocks'][i])
                    for r in records]
            if all(exact>=461 and cross<461 and exact-cross>=52 for exact,cross in pair):
                costs[name].append(block)
    final_winner = earlier = None
    if all(complete.values()):
        for a,b in (SCHEDULES,SCHEDULES[::-1]):
            pairs = [(results[a][str(s)]['Cross'],results[b][str(s)]['Cross']) for s in STARTS]
            if reliable[a] and all(x['curve'][-1]['total']-y['curve'][-1]['total'] >= 154
                                   for x,y in pairs):
                final_winner = a
            if reliable[a] and reliable[b] and all(y['sustained']-x['sustained'] >= 480
                                                  for x,y in pairs):
                earlier = a
    return dict(complete=complete, reliable=reliable, restricted_attention_cost=costs,
                final_winner=final_winner, earlier=earlier)


def audit_main(folder, setup, probes):
    results = {}
    expected = {f'{name}-1470-Dense' for name in SCHEDULES}
    for name in setup['eligible']:
        results[name] = {}
        for seed in STARTS:
            pair = results[name][str(seed)] = {}
            for arm in ('Dense','Exact'):
                pair[arm] = audit_fit(folder,setup,probes,name,seed,arm)
            if all(r['curve'][-1]['passed'] for r in pair.values()):
                for arm in ('Local','Cross'):
                    pair[arm] = audit_fit(folder,setup,probes,name,seed,arm)
            expected.update(f'{name}-{seed}-{arm}' for arm in pair)
    require({p.parent.name for p in folder.glob('*/record.json')} == expected, 'extra or missing fits')
    require({str(p.relative_to(folder)) for p in folder.glob('*/*.pt')} ==
            {f'{stem}/{step}.pt' for stem in expected for step in TIMES[1:]}, 'checkpoint inventory')
    verdict = decide(results)
    save_audit(folder/'scores.json', results)
    save_audit(folder/'decision.json', verdict)
    print(json.dumps(verdict,indent=2))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    setup = json.loads((args.folder/('pilot.json' if args.pilot else 'setup.json')).read_text())
    require(setup['gpu'] == torch.cuda.get_device_name(), 'wrong GPU')
    for name, expected in setup['sources'].items():
        require(sha256((DEV/name).read_bytes()).hexdigest() == expected, 'source mismatch')
    probes = data_check(setup)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        (audit_pilot if args.pilot else audit_main)(args.folder, setup, probes)
    print('Checkpoint audit passed.')


if __name__ == '__main__':
    main()
