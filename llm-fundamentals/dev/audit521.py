"""F521. Independent CPU replay of the visible tree, calls and vocabulary scores."""
from pathlib import Path
import sys
import numpy as np

from audit257 import digest, load
from audit444 import walk

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00509-recsa-trigger.json'
POLICIES = ('Age4', 'Always', 'Equal', 'Trigger', 'Switch', 'Uncertain')
eq = np.testing.assert_array_equal


def check_archive(path):
    result = load(path/'verified.json')
    assert result == load(path/'scores.json')
    assert result['setup'] == digest(path/'setup.json')
    assert result['raw'] == digest(path/'outputs.npz')
    return result


def provenance(out, paths):
    result = check_archive(out)
    cfg = load(out/'setup.json')
    spec = load(SPEC)
    assert cfg['reference'] == digest(out/'reference.npz')
    assert len(cfg['parallel_error']) == 3 and max(cfg['parallel_error']) <= .25
    assert cfg['spec_sha256'] == digest(SPEC)
    assert spec['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    for name, sha in cfg['code'].items():
        assert sha == digest(HERE/(name+'.py')), name
    observations = {o['group']: o for o in cfg['observations']}
    for section in ('input', 'control', 'measurement'):
        for test in spec[section]:
            obs = observations[test['group']]
            assert obs['metric'] == 'errors' and obs['value'] == 0
            assert obs['count'] >= test['min_count']
    for key, path in [('f516', paths[-2]), ('f459', paths[-1])]:
        assert cfg[key] == digest(path/'verified.json')
        check_archive(path)
    f257, f435, f441 = paths[0], paths[6], paths[7]
    for source in paths[-2:]:
        prior = load(source/'setup.json')
        assert prior['f257'] == digest(f257/'verified.json')
        assert prior['f441'] == digest(f441/'verified.json')
    assert digest(f257/'report.bin') == load(f257/'verified.json')['splits']['report']['sha']
    assert digest(f441/'pairs.npz') == load(f441/'setup.json')['pairs']
    assert digest(f441/'lookup-8192.pt') == load(f441/'verified.json')['training']['weights'][-1]
    assert digest(f435/'DenseLong-16384.pt') == load(paths[-2]/'setup.json')['checkpoint']
    return result


def check_tree(data, f257, f459, labels, complete):
    """Rebuild each beam from the prefix alone, including when the gate would decline."""
    text = np.memmap(f257/'report.bin', mode='r', dtype='<u2', shape=(120, 16385))
    eq(data['target'], text[:, -128:])
    with np.load(f459/'outputs.npz') as old:
        eq(data['target'], old['target'])
        offsets, slots, keys, queries, remote = (old[k] for k in
            ('offsets', 'slots', 'keys', 'queries', 'remote'))
    assert offsets[0] == 0 and offsets[-1] == len(keys) == len(slots)
    missing = np.zeros((120, 128), dtype=bool)
    for i, seq in enumerate(text):
        start, end = offsets[i:i+2]
        centers = slots[start:end]
        ids = np.arange(24, 16384-56)
        eq(centers, ids[(labels[seq[ids]] > 0) & complete[seq[ids+1]]])
        for j, pos in enumerate(range(16256, 16384)):
            count = np.count_nonzero(centers <= pos-512)
            assert count > 0 and count == remote[i, j]
            name = labels[seq[pos+1]]
            missing[i, j] = name > 0 and name not in labels[seq[centers[:count]]]
            rank, work = walk(keys[start:start+count], queries[i, j], 'Group', 0)
            assert centers[rank[0]] == data['pos'][i, j], (i, j)
            assert data['work'][i, j] == work, (i, j)
    eq(missing, data['absent'])
    assert missing.sum() >= 50
    return missing


def forecasts(raw, flag):
    """Decode two BF16 distributions and select every edit or token independently."""
    assert raw.dtype == np.int16 and raw.shape[-2:] == (2, 10000)
    bits = raw.view('u2').astype('u4') << 16
    logits = bits.view('f4').astype('f8')
    assert np.isfinite(logits).all()
    exp = np.exp(logits-logits.max(-1, keepdims=True))
    probs = exp/exp.sum(-1, keepdims=True)
    base, group = probs[..., 0, :], probs[..., 1, :]
    mix = (base+group)/2
    calls = base[..., flag].sum(-1) >= .10
    unsure = calls & (base.max(-1) < .5)
    all_rows = np.ones_like(calls)
    yield 'Age4', base, ~all_rows
    yield 'Always', group, all_rows
    yield 'Equal', mix, all_rows
    for policy, use, alternative in [('Trigger', calls, mix), ('Switch', calls, group),
                                      ('Uncertain', unsure, mix)]:
        yield policy, np.where(use[..., None], alternative, base), use


def check_pairs(data, f516, flag, rows):
    targets = data['tgt']
    with np.load(f516/'outputs.npz') as ref:
        eq(targets, ref['tgt'])
        assert targets.shape == (384, 2) and flag[targets].all()
        for case, anchor, total in [('Lead', 'Age4', 295), ('Gap', 'Always', 88)]:
            assert data[case].shape == (384, 2, 2, 10000)
            wins, first = {}, {}
            for policy, p, calls in forecasts(data[case], flag):
                assert calls.sum() == rows[policy][case]['calls']
                correct = p[np.arange(384)[:, None], np.arange(2), targets]
                foil = p[np.arange(384)[:, None], np.arange(2), targets[:, ::-1]]
                wins[policy] = (correct > foil).all(1)
                top = p.argmax(-1)
                first[policy] = top == targets
                if policy in ('Age4', 'Always'):
                    prefix = case+('Group' if policy == 'Always' else 'Age4')
                    z = ref[prefix+'_scores']
                    values = p[np.arange(384)[:, None, None], np.arange(2)[:, None], targets[:, None]]
                    np.testing.assert_allclose(np.log2(values), z, atol=1.e-10, rtol=0)
                    eq(wins[policy], (z[:, 0, 0] > z[:, 0, 1]) & (z[:, 1, 1] > z[:, 1, 0]))
                    eq(top, ref[prefix+'_first'])
            assert wins[anchor].sum() == total
            for policy in POLICIES:
                row = rows[policy][case]
                both = first[policy].all(1)
                assert row['pairs'] == wins[policy].sum()
                assert row['first'] == first[policy].sum() and row['both'] == both.sum()
                assert row['kept'] == (wins[policy] & wins[anchor]).sum()
                assert row['kept_both'] == (both & first[anchor].all(1)).sum()


def check_windows(data, flag, missing, result):
    rows = result['policies']
    truth = data['target']
    masks = dict(overall=np.ones_like(missing), names=flag[truth], absent=missing)
    masks['other'] = ~masks['names']
    assert masks['names'].sum() == 588
    losses = {k: np.empty((120, 128)) for k in POLICIES}
    top = {k: np.empty_like(truth) for k in POLICIES}
    calls = {k: np.empty_like(missing) for k in POLICIES}
    assert data['ordinary'].shape == (120, 128, 2, 10000)
    for i, raw in enumerate(data['ordinary']):
        for k, p, used in forecasts(raw, flag):
            losses[k][i] = -np.log2(p[np.arange(128), truth[i]])
            top[k][i] = p.argmax(-1)
            calls[k][i] = used
    # Resample entire windows. The eligible target denominator varies across draws.
    draw = np.random.default_rng(5211).integers(120, size=(5000, 120))
    weights = np.stack([np.bincount(ids, minlength=120) for ids in draw])
    for k in POLICIES:
        row = rows[k]['ordinary']
        assert (top[k] == truth).sum() == row['correct'] and calls[k].sum() == row['calls']
        assert data['work'][calls[k]].sum() == row['work']
        assert ((top['Age4'] == truth) & (top[k] != truth)).sum() == row['harm']
        assert calls[k][missing].sum() == row['absent_calls']
        assert (top[k][missing] != top['Age4'][missing]).sum() == row['absent_flips']
        delta = losses[k]-losses['Age4']
        assert (delta > 2).sum() == row['tail']
        np.testing.assert_allclose(row['bits'], losses[k].mean(), atol=1e-12, rtol=0)
        for name, mask in masks.items():
            draws = (weights @ (delta*mask).sum(1))/(weights @ mask.sum(1))
            interval = [delta[mask].mean(), *np.percentile(draws, [2.5, 97.5])]
            np.testing.assert_allclose(row[name], interval, atol=1e-11, rtol=0)
    rate = calls['Trigger'].mean(1)
    expected = (losses['Equal']-losses['Age4'])*rate[:, None]
    np.testing.assert_allclose([result['random_expectation'], result['random_names']],
        [expected.mean(), expected[masks['names']].mean()], atol=1e-12, rtol=0)


def verdict(rows, policy):
    proposed = rows[policy]
    for case, anchor in [('Lead', 'Age4'), ('Gap', 'Always')]:
        for keep, metric in [('kept', 'pairs'), ('kept_both', 'both')]:
            if proposed[case][keep]*10 < 9*rows[anchor][case][metric]:
                return 'negative'
    costs = proposed['ordinary']
    if costs['calls'] > .15*120*128 or costs['overall'][0] > .002 or costs['names'][0] > .05:
        return 'negative'
    if costs['overall'][2] > .002 or costs['names'][2] > .05:
        return 'inconclusive'
    return 'success'


def main(out, *paths):
    assert len(paths) == 14
    result = provenance(out, paths)
    rows = result['policies']
    with np.load(paths[7]/'pairs.npz') as lex:
        labels, complete = lex['labels'], lex['complete']
    flag = labels > 0
    assert flag.shape == (10000,) and flag.sum() == 404
    with np.load(out/'outputs.npz') as saved:
        data = dict(saved)
    with np.load(out/'reference.npz') as before:
        for case in ('Gap', 'Lead'):
            eq(before[case], data[case])
    eq(flag, data['flag'])
    missing = check_tree(data, paths[0], paths[-1], labels, complete)
    assert missing.sum() == result['missing']
    check_pairs(data, paths[-2], flag, rows)
    check_windows(data, flag, missing, result)
    for policy in POLICIES:
        assert verdict(rows, policy) == rows[policy]['decision']
    assert rows['Trigger']['decision'] == result['decision']
    print('CPU audit verified visible groups, triggers, retained identities, full-vocabulary '
          'first choices, paired costs and decision.')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
