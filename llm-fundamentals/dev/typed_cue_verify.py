"""F147: rebuild typed probes, audit pilot admission and replay all saved decisions."""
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
from rare_cue_verify import audit_work, passed, rebuild, totals

TASKS = ('1', 'typed', '128', '16')
ARMS = ('Dense', 'Exact', 'Cross', 'Local')
SEEDS = (1471, 1472)
DEV = Path(__file__).resolve().parent


def regenerate(task, seed, held):
    if task != 'typed':
        return rebuild(task, seed, False, held)
    raw, _ = rebuild('decoy', seed, False, held)
    # Use the two digit positions in the independent F145 fixture.
    i, j, k = np.where(raw < 56)
    labels = raw[i[::2], j[::2], k[::2]].astype(np.int64).reshape(-1,8)-48
    require(np.all(k[1::2]//128 == 1+k[::2]//128), 'second digit position')
    raw[i[1::2], j[1::2], k[1::2]] += 49
    return raw, sha256(raw.tobytes()+labels.tobytes()).hexdigest()


def data_check(setup):
    signatures, probes = {}, {}
    for task in TASKS:
        seen = set()
        for seed in (1470, *SEEDS, 147900, 147999):
            held = seed >= 147900
            data, signature = regenerate(task, seed, held)
            suffixes = {row[-640:].tobytes() for row in data[:, 0]}
            require(len(suffixes) == len(data) and seen.isdisjoint(suffixes), 'suffix reuse')
            require(np.all(data[:, :1, -640:] == data[:, :, -640:]), 'suffix shortcut')
            seen.update(suffixes)
            signatures[f'{task}-{seed}'] = signature
            if held:
                probes[task, seed] = data
    require(signatures == setup['inputs'], 'input identity')
    return probes


def count_answers(data, guesses, task):
    if task == 'typed':
        # Convert the letter to the evaluator's index only after scoring.
        require(np.all((data >= 97).sum(-1) == 1), 'missing distractor')
        return totals(np.where(data >= 97, data-49, data), guesses, 'decoy')
    return totals(data, guesses, task)


def audit_fit(folder, setup, data, task, arm, seed, probe):
    stem = folder/f'{task}-{arm}-{seed}'
    row = json.loads(stem.with_suffix('.json').read_text())
    require((task, arm, seed, probe) ==
            tuple(row[k] for k in ('task', 'arm', 'seed', 'probe')), 'wrong fit')
    require(row['sources'] == setup['sources'] and
            row['inputs'] == setup['inputs'][f'{task}-{seed}'] and
            row['held'] == setup['inputs'][f'{task}-{probe}'], 'source or data mismatch')
    steps = 480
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
        groups = count_answers(data, guesses, task)
        require(row[key]['predictions'] == guesses.tolist() and row[key]['groups'] == groups,
                f'{stem.name} {key} decisions')
        if arm == 'Local' or key == 'erased':
            require((scores == scores[:, :1]).all() and all(r['correct'] == 64 for r in groups),
                    'remote leak')
    print(stem.name, row['final']['groups'])
    return row['final']['groups']


def audit_pilot(folder, setup, probes):
    selected = []
    for task in TASKS:
        groups = audit_fit(folder, setup, probes[task,147900], task, 'Dense', 1470, 147900)
        require(groups == setup['pilot'][task], 'reported pilot differs from replay')
        if passed(groups):
            selected.append(task)
        errors = int(passed(groups) != (task in setup['eligible']))
        setup['observations'].append(dict(metric='gate errors', group=task, value=errors,
                                          count=6 if task == 'typed' else 3))
    require(selected == setup['eligible'], 'wrong level selection')
    setup['observations'].append(dict(metric='eligible tasks', group='Dense',
                                      value=len(selected), count=4))
    print('Passing levels', selected)
    save_once(folder/'setup.json', setup)


def decision(scores, qualified):
    status = {t:all(passed(scores[s,t,'Cross']) for s in SEEDS) for t in qualified}
    gaps = []
    for i, block in enumerate((1, 5, 9)):
        for task in qualified:
            for metric, count in ([('correct',512),('recovered',448)] if task == 'typed'
                                  else [('correct',512)]):
                match = True
                for s in SEEDS:
                    a = scores[s,task,'Exact'][i][metric]
                    b = scores[s,task,'Cross'][i][metric]
                    match &= a >= .9*count > b and a-b >= .1*count
                if match:
                    def clears(t):
                        return t in qualified and all(scores[s,t,'Cross'][i]['correct'] >= 461
                                                      for s in SEEDS)
                    gaps.append(dict(task=task, block=block, metric=metric,
                                     repeated_pass=clears('128'), clean_pass=clears('1')))
    return dict(success=all(status.get(t, False) for t in TASKS), levels=status,
                attention_gaps=gaps)


def save_once(path, record):
    if path.exists():
        require(json.loads(path.read_text()) == record, 'audit disagrees with archive')
    else:
        path.write_text(json.dumps(record, indent=2)+'\n')


def audit_main(folder, setup, probes):
    scores, qualified = {}, []
    for task in setup['eligible']:
        for seed in SEEDS:
            dense = audit_fit(folder, setup, probes[task,147999], task, 'Dense', seed, 147999)
            scores[seed, task, 'Dense'] = dense
            if not passed(dense):
                break
        else:
            qualified.append(task)
    for task in qualified:
        for seed in SEEDS:
            for arm in ARMS[1:]:
                scores[seed, task, arm] = audit_fit(
                    folder, setup, probes[task,147999], task, arm, seed, 147999)
    measured = {p.stem for p in folder.glob('*.pt')}
    expected = {f'{t}-{a}-{s}' for s,t,a in scores} | {f'{t}-Dense-1470' for t in TASKS}
    require(measured == expected, 'unplanned checkpoint or incomplete run')
    verdict = decision(scores, qualified)
    save_once(folder/'decision.json', verdict)
    print(json.dumps(verdict, indent=2))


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
