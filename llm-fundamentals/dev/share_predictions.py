"""F00052. Frozen probabilities, same text order, different visit endpoints."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

import cautious
import endings_in_context as ec
import matched_text as mt
import new_passages as f50
import small_networks as sn
import tiny_experts as te
import two_paths

ORIGINAL = '51048b36b6f5b16ed114547419ea1ca2791e46084548e1c3c1cfc9b3e40aef81'
ARMS = ('Tree', 'Joint27', 'Quarter', 'Half', 'Filter')
SETS = ('primary', 'tail')
MIXED = ('512-S', '512-G', '64-S', '64-G')


def inputs(args):
    ref = json.loads((args.source/'summary.json').read_text())
    assert ec.digest(args.source/'summary.json') == ORIGINAL
    manifest = (args.source/'SHA256SUMS').read_text().splitlines()
    for row in manifest:
        expected, key = row.split('  ', 1)
        assert ec.digest(args.source/key) == expected, key
    for name, files in f50.FILES.items():
        assert ref['files'][name] == files
        for key, expected in files.items():
            assert ec.digest(getattr(args, name)/key) == expected
    train, _, meta = mt.corpora()
    model = te.Model(200, 0)
    joint = json.loads((args.joint/'summary.json').read_text())
    assert meta == joint['data'] and meta['post'] == ref['training']
    state = torch.load(args.joint/'SG-4096.pt', weights_only=True, map_location='cpu')
    model.load_state_dict(state['model'])
    model.eval().requires_grad_(False)
    assert state['step'] == 4096 and te.model_hash(model) == joint['records']['SG'][-1]['model']
    tree = cautious.cautious(f50.load_tree(args.tree))
    assert cautious.FACTOR == json.loads((args.cautious/'summary.json').read_text())['factor'] == 8
    data = {}
    for name in SETS:
        data[name] = {}
        for key in 'SG':
            with np.load(args.source/f'{name}-{key}.npz', allow_pickle=False) as d:
                raw = d['raw'].tobytes()
                assert mt.digest(raw) == f50.PASSAGES[name][key]
                assert raw[:1] != b' ' and raw[-1:] != b' ' and b'  ' not in raw
                data[name][key] = raw
    return train, data, model, tree


def visits(n, scale, first):
    """Recover F00050 visits before adjacent same-source visits merged."""
    rng = random.Random(2750 + scale)
    v = []
    for side in (0, 1):
        left = n
        while left:
            size = min(left, rng.randint(scale//2, 3*scale//2))
            v.append((side, size))
            left -= size
    rng.shuffle(v)
    role = np.array([k for k, _ in v], dtype=np.uint8)
    role = role ^ role[0] ^ first
    size = np.array([j for _, j in v], dtype=np.int64)
    np.testing.assert_array_equal(np.repeat(role, size), f50.schedule(n, scale) ^ first)
    return role, size


def nearest(original, slots):
    """Minimize sum of movements over strictly increasing slots, then earliest sequence."""
    original, slots = np.asarray(original, np.int64), np.asarray(slots, np.int64)
    if len(slots) < len(original):
        raise ValueError('Too few word boundaries for this schedule')
    assert (np.diff(original) > 0).all() and (np.diff(slots) > 0).all()
    # dp[i,j] is the cheapest suffix assignment using endpoints i: and slots j:.
    dp = np.zeros((len(original)+1, len(slots)+1), dtype=np.int64)
    dp[:-1, -1] = 2**55
    for i in reversed(range(len(original))):
        cost = abs(slots - original[i]) + dp[i+1, 1:]
        dp[i, :-1] = np.minimum.accumulate(cost[::-1])[::-1]
    chosen = np.empty_like(original)
    j = 0
    for i, target in enumerate(original):
        # Take the first feasible optimum before resolving ranks further right.
        cost = abs(slots[j:] - target) + dp[i+1, j+1:]
        k = int(cost.argmin())
        assert cost[k] == dp[i, j]
        j += k
        chosen[i] = slots[j]
        j += 1
    assert abs(chosen-original).sum() == dp[0, 0]
    return chosen


def schedule(data, key, words):
    n = len(data['S'])
    assert len(data['G']) == n
    first = int(key[-1] == 'G')
    if '-' not in key:
        assert not words
        return dict(roles=np.array([first], np.uint8), sizes=np.array([n]), shift=np.zeros(1, int))
    role, old_size = visits(n, int(key.split('-')[0]), first)
    sizes = old_size.copy()
    delta = np.zeros_like(sizes)
    if words:
        for side, name in enumerate('SG'):
            raw = np.frombuffer(data[name], dtype=np.uint8)
            slots = np.flatnonzero(raw[:-1] == 32)+1
            which = np.flatnonzero(role == side)
            ends = old_size[which].cumsum()[:-1]
            relocated = nearest(ends, slots)
            delta[which[:-1]] = relocated - ends
            sizes[which] = np.diff(np.r_[0, relocated, n])
    assert (sizes > 0).all()
    return dict(roles=role, sizes=sizes, shift=delta)


def stream(data, plan, words):
    roles, sizes = plan['roles'], plan['sizes']
    labels = np.repeat(roles, sizes)
    raw = np.empty(len(labels), dtype=np.uint8)
    for side in set(roles.tolist()):
        raw[labels == side] = np.frombuffer(data['SG'[side]], np.uint8)
    cuts = np.flatnonzero(labels[1:] != labels[:-1])+1
    change = np.flatnonzero(roles[1:] != roles[:-1])+1
    np.testing.assert_array_equal(cuts, sizes.cumsum()[change-1])
    before, after = raw[cuts-1] == 32, raw[cuts] == 32
    if words:
        assert before[:-1].all() and not before[-1] and not after.any()
        assert not ((raw[:-1] == 32) & (raw[1:] == 32)).any()
    return raw.tobytes(), labels, cuts


def mix(tree, joint):
    costs = np.column_stack((tree, joint))
    prior = two_paths.filter_prior(costs, switch=1/256)
    return dict(Quarter=two_paths.mix_loss(costs, .25), Half=two_paths.mix_loss(costs, .5),
                Filter=two_paths.mix_loss(costs, prior), prior=prior)


def predict(tree, model, raw):
    scores = f50.transformer(model, raw)
    scores['Tree'] = tree.score(sn.samples(raw))['tree8']
    scores.update(mix(scores['Tree'], scores['Joint27']))
    assert all(np.isfinite(s).all() and s.min() >= 0 for s in scores.values())
    return scores


def describe(d):
    raw, labels, cuts = d['raw'], d['labels'], d['cuts']
    switch = np.zeros(len(raw), dtype=bool)
    switch[cuts] = True
    age = ec.since(switch)[8:]
    def summary(mask):
        assert mask.any()
        values = {key: float(d[key][mask].mean()) for key in ARMS}
        return dict(values, n=int(mask.sum()), gain=values['Tree']-values['Quarter'],
                    joint_prior=float(d['prior'][mask].mean()))
    case = dict(digest=mt.digest(raw.tobytes()), all=summary(np.ones(len(age), dtype=bool)))
    for side in set(labels.tolist()):
        case['SG'[side]] = summary(labels[8:] == side)
    if len(cuts):
        before, after = raw[cuts-1] == 32, raw[cuts] == 32
        move = abs(d['shift'])
        case['cuts'] = dict(visits=len(d['sizes']), changes=len(cuts),
                            after_space=int(before.sum()), before_space=int(after.sum()),
                            double=int((before & after).sum()), letters=int((~before & ~after).sum()),
                            movable=len(move)-2, moved=int((move > 0).sum()), max=int(move.max()),
                            mean=float(move.sum()/(len(move)-2)))
        case['first8'] = summary((age >= 0) & (age < 8))
        case['later'] = summary(age >= 8)
    return case


def stop_before_words(original):
    return all(original['primary-512-'+key]['all']['gain'] < -.02 for key in 'SG')


def decision(words):
    assert len(words) == 8
    failures = []
    for key, case in words.items():
        for subset in ('all', 'S', 'G'):
            threshold = .02 if '-512-' in key and subset == 'all' else -.02
            if case[subset]['gain'] < threshold:
                failures.append(dict(stream=key, group=subset, gain=case[subset]['gain'],
                                     required=threshold))
    return dict(stopped=False, passed=not failures, failures=failures)


def original_check(path, d):
    with np.load(path, allow_pickle=False) as prior:
        for key in ('Joint27', 'Joint256', 'history', 'raw'):
            np.testing.assert_array_equal(prior[key], d[key])
        np.testing.assert_array_equal(prior['8D'], d['Tree'])
        np.testing.assert_array_equal(prior['label'], d['labels'][8:])
        np.testing.assert_array_equal(np.flatnonzero(prior['switch'])+8, d['cuts'])


def run(args):
    verify = args.action == 'verify'
    if not verify:
        args.out.mkdir(exist_ok=True, parents=True)
        if any(args.out.iterdir()):
            raise FileExistsError('Choose an empty output folder')
    train, data, model, tree = inputs(args)
    if verify:
        from check_share_predictions import Audit
        audit = Audit(train, model, tree)
    report = dict(source=ORIGINAL, inputs=f50.FILES, cases={})
    for stage in ('original', 'words'):
        words = stage == 'words'
        cases = {}
        for name in SETS:
            for key in (MIXED if words else ('S', 'G') + MIXED):
                tag = name+'-'+key
                plan = schedule(data[name], key, words)
                raw, labels, cuts = stream(data[name], plan, words)
                assert not mt.matches(raw, train)
                d = predict(tree, model, raw)
                error = f50.prefix_check(model, raw, d)
                d.update(plan, raw=np.frombuffer(raw, dtype=np.uint8), labels=labels, cuts=cuts)
                case = describe(d)
                case['prefix_error'] = error
                if words:
                    with np.load(args.out/f'original-{tag}.npz', allow_pickle=False) as ref:
                        np.testing.assert_array_equal(ref['roles'], d['roles'])
                        moved = abs(d['cuts'] - ref['cuts'])
                        case['cuts'].update(timing_moved=int((moved > 0).sum()),
                                            timing_mean=float(moved.mean()), timing_max=int(moved.max()))
                else:
                    original_check(args.source/f'{tag}.npz', d)
                cases[tag] = case
                path = args.out/f'{stage}-{tag}.npz'
                if verify:
                    with np.load(path, allow_pickle=False) as saved:
                        assert set(saved.files) == set(d)
                        for k, value in d.items():
                            np.testing.assert_array_equal(value, saved[k])
                    audit.check(stage, tag, data[name], d)
                else:
                    np.savez_compressed(path, **d)
                print(stage, tag, case['all'], flush=True)
        report['cases'][stage] = cases
        if not words and stop_before_words(cases):
            report['decision'] = dict(stopped=True, passed=False)
            break
        if words:
            report['decision'] = decision(cases)
    path = args.out/'summary.json'
    if verify:
        assert json.loads(path.read_text()) == report
        audit.save(args.out)
    else:
        path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print('Verified' if verify else 'Finished', report['decision'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('run', 'verify', 'page'))
    for name in ('joint', 'tree', 'cautious', 'source', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.action == 'page':
        from share_page import page
        page(args.out)
    else:
        run(args)
