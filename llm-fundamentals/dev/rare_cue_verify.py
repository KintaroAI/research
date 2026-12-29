"""Audit F145 held predictions from checkpoints, regenerating all draws independently."""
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

TASKS = ('decoy', '1', '16', '128')
ARMS = ('Dense', 'Exact', 'Cross', 'Local')
SEEDS = (1451, 1452)
DEV = Path(__file__).resolve().parent


def rebuild(task, seed, fixed, held):
    """Assemble digits by coordinates, independently of the training code."""
    n = 192 if held else (960 if fixed else 480)
    rng = np.random.default_rng(seed if held else 145000+seed)
    raw = rng.integers(65, 91, size=(n, 2048), dtype=np.uint8)
    raw[:, -1] = 63
    jitter, noise = rng.random(n), rng.random(n)
    if held:
        base = np.repeat([0, 512, 1024], 64)
        answers = np.broadcast_to(np.arange(8), (n, 8))
        other = np.array([rng.permutation(list(range(8))*8) for _ in range(3)]).flatten()
    else:
        base = rng.permutation([0, 512, 1024]*(n//3))
        answers = np.array([rng.permutation(8) for _ in range(n)])
        other = rng.integers(8, size=n)
    w = 1 if task == 'decoy' else int(task)
    j = base+((128-w)//2 if fixed else np.floor(jitter*(129-w)).astype(int))
    k = base+128+(63 if fixed else np.floor(noise*128).astype(int))
    if task == 'decoy':
        raw[np.arange(n), k] = 48+other
    x = np.tile(raw[:, None, :], (1, 8, 1))
    for offset in range(w):
        x[np.arange(n), :, j+offset] = 48+answers
    require(np.array_equal(x[np.arange(n), :, j], 48+answers), 'bad answer bytes')
    require(np.all(np.sort(answers) == np.arange(8)), 'label balance')
    require(np.all(np.sum(x < 56, -1) == w+(task == 'decoy')), 'digit count')
    if task == 'decoy':
        require(np.all(x[np.arange(n), :, k] == 48+other[:, None]), 'decoy identity')
    return x, sha256(x.tobytes()+answers.tobytes()).hexdigest()


def data_check(setup):
    fixed, probe = setup['centered'], setup['probe']
    signatures, cases = {}, {}
    for task in TASKS:
        seen = set()
        for seed in (setup['pilot'], *SEEDS, probe, 145999):
            held = seed == probe or seed == 145999
            data, signature = rebuild(task, seed, fixed, held)
            suffixes = {row[-640:].tobytes() for row in data[:, 0]}
            require(len(suffixes) == len(data) and seen.isdisjoint(suffixes), 'suffix reuse')
            require(np.all(data[:, :1, -640:] == data[:, :, -640:]), 'suffix shortcut')
            seen.update(suffixes)
            signatures[f'{task}-{seed}'] = signature
            if held:
                cases[task, seed] = data
    require(signatures == setup['inputs'], 'input identity')
    return cases


def audit_work(arm):
    width = 256 if arm == 'Dense' else 128
    dense = arm in ('Dense', 'Exact')
    slots = sum(i+1 if dense else 133+i%128 for i in range(2048))
    return dict(projection_macs=2048*4*12*256*width, output_macs=65536,
                causal_slots=slots, attention_macs=slots*4*4*64*2,
                rectangle_per_head=2048*(2048 if dense else 260))


def totals(data, answers, task):
    results = []
    for block, rows, pred in zip((1, 5, 9), np.split(data, 3), np.split(answers, 3)):
        correct = copied = recovered = conflicts = 0
        for batch, guesses in zip(rows, pred):
            for x, guess in zip(batch, guesses):
                digits = x[x < 56].astype(int)-48
                correct += int(guess == digits[0])
                if task == 'decoy' and digits[0] != digits[-1]:
                    conflicts += 1
                    copied += int(guess == digits[-1])
                    recovered += int(guess == digits[0])
        entry = dict(block=block, correct=correct, count=512)
        if task == 'decoy':
            require(conflicts == 448, 'discordance')
            entry.update(conflicts=conflicts, copied=copied, recovered=recovered)
        results.append(entry)
    return results


def passed(groups):
    return len(groups) == 3 and all(g['correct'] >= 461 and g.get('recovered', 448) >= 404
                                    for g in groups)


def audit_fit(folder, setup, data, task, arm, seed, probe):
    stem = folder/f'{task}-{arm}-{seed}'
    row = json.loads(stem.with_suffix('.json').read_text())
    fixed = setup['centered']
    require((task, arm, seed, probe, fixed) ==
            tuple(row[k] for k in ('task', 'arm', 'seed', 'probe', 'centered')), 'wrong fit')
    require(row['sources'] == setup['sources'] and
            row['inputs'] == setup['inputs'][f'{task}-{seed}'] and
            row['held'] == setup['inputs'][f'{task}-{probe}'], 'source or data mismatch')
    steps = 960 if fixed else 480
    require(row['steps'] == steps and 0 < row['seconds'] < math.inf and
            [r['step'] for r in row['history']] == list(range(40, steps+1, 40)) and
            all(math.isfinite(r[k]) for r in row['history'] for k in ('loss', 'norm')), 'history')
    state = torch.load(stem.with_suffix('.pt'), weights_only=True, map_location='cpu')
    require(shapes(arm) == {k:tuple(v.shape) for k,v in state.items()} and
            all(torch.isfinite(w).all() for w in state.values()), 'invalid parameters')
    require(row['params'] == sum(w.numel() for w in state.values()) and
            row['work'] == audit_work(arm), 'cost accounting')
    torch.manual_seed(seed)
    model = Reader(arm if arm != 'Exact' else 'Cross')
    # Exact has the packed projections of Cross and dense attention in every layer.
    if arm == 'Exact':
        model.kind = 'dense'
    h = sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.numpy().tobytes())
    require(row['initial_hash'] == h.hexdigest(), 'unmatched initialization')
    model.cuda().eval()
    inputs = torch.tensor(data, device='cuda', dtype=torch.long)
    for key in (('initial', 'final', 'erased') if arm == 'Cross' else ('initial', 'final')):
        if key == 'final':
            model.load_state_dict(state)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            scores = torch.stack([model(batch, last=True, erase=key == 'erased')[:, 48:56]
                                  for batch in inputs])
        require(torch.isfinite(scores).all(), 'nonfinite scores')
        guesses = scores.float().cpu().numpy().argmax(-1)
        groups = totals(data, guesses, task)
        require(row[key]['predictions'] == guesses.tolist() and row[key]['groups'] == groups,
                f'{stem.name} {key} decisions')
        if arm == 'Local' or key == 'erased':
            require((scores == scores[:, :1]).all() and all(r['correct'] == 64 for r in groups),
                    'remote leak')
    print(stem.name, row['final']['groups'])
    return row['final']['groups']


def audit_pilot(folder, setup):
    prior = json.loads((folder/'pilot-1450.json').read_text())
    require(prior['passed'] != setup['centered'], 'invalid fallback')
    for seed, probe in ([(1450, 145900), (1453, 145903)] if setup['centered'] else [(1450, 145900)]):
        attempt = json.loads((folder/f'pilot-{seed}.json').read_text())
        require(attempt['pilot'] == seed and attempt['probe'] == probe and
                attempt['centered'] == (seed == 1453), 'pilot mismatch')
        if seed == setup['pilot']:
            require(attempt == setup, 'admission diverged from pilot')
        cases = data_check(attempt)
        gates = {(r['metric'], r['group']):(r['value'],r['count']) for r in attempt['observations']}
        for task in TASKS:
            groups = audit_fit(folder, attempt, cases[task, probe], task, 'Dense', seed, probe)
            for g in groups:
                label = f"{task} block {g['block']}"
                require(gates['Dense accuracy', label] == (g['correct']/512,512), 'pilot gate')
                if task == 'decoy':
                    require(gates['Dense conflicts', label] == (g['recovered']/448,448), 'decoy gate')
            if not passed(groups):
                break
        require(attempt['passed'] == passed(groups), 'pilot decision')
    require(setup['pilot'] == seed, 'inconsistent selected pilot')
    print('Dense gate:', 'passed' if setup['passed'] else 'blocked, do not run the comparison')


def audit_main(folder, setup):
    cases = data_check(setup)
    scores = {}
    for seed in SEEDS:
        for task in TASKS:
            for arm in ARMS:
                result = audit_fit(folder, setup, cases[task, 145999], task, arm, seed, 145999)
                if arm == 'Dense':
                    require(passed(result), 'Dense control failed')
                scores[seed, task, arm] = result
    success = all(passed(scores[s, t, 'Cross']) for s in SEEDS for t in TASKS)
    gaps = []
    for i, block in enumerate((1, 5, 9)):
        for task in TASKS:
            for metric, count in ([('correct',512),('recovered',448)] if task == 'decoy'
                                  else [('correct',512)]):
                match = True
                for s in SEEDS:
                    a = scores[s, task, 'Exact'][i][metric]
                    b = scores[s, task, 'Cross'][i][metric]
                    match &= a >= .9*count > b and a-b >= .1*count
                if match:
                    baseline = all(scores[s, '128', 'Cross'][i]['correct'] >= 461 for s in SEEDS)
                    gaps.append(dict(task=task, block=block, metric=metric, repeated_pass=baseline))
    decision = dict(success=success, attention_gaps=gaps)
    print(json.dumps(decision, indent=2))
    record = folder/'decision.json'
    if record.exists():
        require(json.loads(record.read_text()) == decision, 'changed verdict')
    else:
        record.write_text(json.dumps(decision, indent=2)+'\n')


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    setup = json.loads((args.folder/'setup.json').read_text())
    require(setup['gpu'] == torch.cuda.get_device_name(), 'wrong GPU')
    for name, expected in setup['sources'].items():
        require(sha256((DEV/name).read_bytes()).hexdigest() == expected, 'source mismatch')
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        if args.pilot:
            audit_pilot(args.folder, setup)
        else:
            require(setup['passed'], 'Dense gate blocked the comparison')
            audit_main(args.folder, setup)
    print('Checkpoint audit passed.')


if __name__ == '__main__':
    main()
