"""F00046. CPU replay of the frozen F00042 banks on continuous hidden visits."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import independent_mlp
import matched_text as text
import network_overlap
import small_networks as sn
import two_paths

F42 = '4e9eaf09fd086c275073ef376e167eeaa3a1a88cc39944788fbf63b49c75ab01'
HERE = Path(__file__).resolve().parent
ARMS = ('S4', 'G4', 'Counts', 'Static', 'Hybrid', 'Pair')
GROUPS = ('unused', 'collision', 'four', 'conflict', 'compatible')
HAZARD = 1 / 256


def digest(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def load_base(base):
    # Anchor the trained tensors, source versions and data to the F00042 report.
    manifest = {k: v for v, k in (row.split('  ', 1) for row in
                                 (base / 'SHA256SUMS').read_text().splitlines())}
    assert manifest['summary.json'] == F42
    needed = ('summary.json', '20000-S4.pt', '20000-G4.pt', '20000.npz')
    for key in needed:
        assert digest(base / key) == manifest[key], key
    ref = json.loads((base / 'summary.json').read_text())
    assert all(digest(HERE / file) == value for file, value in ref['code'].items())
    table = sn.dispatch()
    assert ref['seed'] == 2742 and ref['table'] == text.digest(table.tobytes())
    train, probes, meta = text.corpora()
    assert meta == ref['data']
    reference = ref['arms']['20000']
    nets = {}
    for tag in ('S4', 'G4'):
        state = torch.load(base / f'20000-{tag}.pt', weights_only=True, map_location='cpu')
        assert set(state) == {'weights', 'steps'}
        for key, tensor in state.items():
            assert sn.hash_tensor(tensor) == reference['state'][tag][key]
        nets[tag] = state['weights']
        assert nets[tag].shape == (20000, 3931) and nets[tag].dtype == torch.float32
    counts = sn.Counts()
    # Four passes through the same positions. Add the smoothing prior only once.
    tr = {k: sn.samples(train[k]) for k in 'SG'}
    with np.load(base / '20000.npz', allow_pickle=False) as archive:
        for key, rows in tr.items():
            ids = sn.suffix(rows[:, :8])
            np.testing.assert_array_equal(np.bincount(table[ids], minlength=20000),
                                          archive['counts-' + key])
            counts.add(ids, rows[:, 8])
        counts.counts *= 4
        counts.totals *= 4
        assert counts.totals.sum() == 8 * 786425
        checked = {}
        for key in 'SG':
            pure = frozen(sn.samples(probes[key]), table, nets, counts)
            checked[key] = {}
            for tag, scores in pure.items():
                if tag == 'Counts':
                    expected = ref['counts']['checks']['G4'][key]
                else:
                    expected = reference['checks'][tag][key]
                    np.testing.assert_allclose(scores, archive[tag + '-' + key],
                                               rtol=0, atol=2e-5)
                difference = float(scores.mean() - expected)
                assert abs(difference) <= 1e-5
                checked[key][tag] = dict(mean=float(scores.mean()), delta=difference)
    print('F00042 pure-probe parity', checked, flush=True)
    return probes, tr['G'], table, nets, counts, checked, {k: manifest[k] for k in needed}


@torch.inference_mode()
def frozen(rows, table, nets, counts):
    """All dispatch and logits use only x. The ninth character only scores them."""
    x = torch.from_numpy(rows[:, :8])
    y = torch.from_numpy(rows[:, 8])
    endings = sn.suffix(rows[:, :8])
    routes = torch.from_numpy(table[endings])
    scores = {}
    for tag, weights in nets.items():
        parts = []
        for start in range(0, len(rows), 1024):
            batch = slice(start, start + 1024)
            pred = independent_mlp._forward(weights.index_select(0, routes[batch]), x[batch])
            parts.append(F.cross_entropy(pred, y[batch], reduction='none'))
        scores[tag] = torch.cat(parts).double().numpy() / math.log(2)
    scores['Counts'] = counts.loss(endings, rows[:, 8])
    assert all(np.isfinite(v).all() and v.min() >= 0 for v in scores.values())
    return scores


def predictions(scores):
    result = dict(scores)
    for arm, alternative in [('Pair', 'S4'), ('Hybrid', 'Counts')]:
        bits = np.column_stack((scores[alternative], scores['G4']))
        w = two_paths.filter_prior(bits, switch=HAZARD)
        result[arm + '_prior'] = w
        result[arm] = two_paths.mix_loss(bits, w)
        if arm == 'Pair':
            result['Static'] = two_paths.mix_loss(bits, .5)
    assert all(np.isfinite(v).all() for v in result.values())
    return result


def intact_windows(seams):
    """For history [i-8,i), a new chunk at i-8 is harmless, at i-7..i is not."""
    visits = np.cumsum(seams)
    return visits[8:] == visits[:-8]


def geometry(scale, first, labels, splice):
    # Mark the hidden 128-character permutation seams inside visits too.
    offsets = np.concatenate([np.arange(lo, hi) for _, lo, hi in text.visits(scale)])
    intact = intact_windows(splice | (offsets % text.BLOCK == 0))
    assert labels[0] == first and len(intact) == 131064
    assert np.bincount(labels).tolist() == [65536, 65536]
    switches = np.r_[False, labels[1:] != labels[:-1]]
    assert not (switches & ~splice).any()
    return dict(label=labels[8:], offset=offsets[8:].astype(np.uint16), intact=intact,
                switch=switches[8:], splice=splice[8:])


def classify(rows, train_g, table):
    """Return one-based F00042 overlap levels. These labels are for analysis only."""
    ending = network_overlap.code(rows, 4)
    known = network_overlap.code(train_g, 4)
    x = network_overlap.code(rows, 8)
    train_x = network_overlap.code(train_g, 8)
    active = np.isin(table[ending], table[known])
    same = np.isin(ending, known)
    context = np.isin(x, train_x)
    answer = np.isin(27*x + rows[:, 8], 27*train_x + train_g[:, 8])
    assert (answer <= context).all() and (context <= same).all() and (same <= active).all()
    return 1 + active.astype(np.uint8) + same + context + answer


def since(events):
    idx = np.arange(len(events))
    last = np.maximum.accumulate(np.where(events, idx, -1))
    return np.where(last < 0, -1, idx - last)


def summarize(d):
    def describe(mask):
        n = int(mask.sum())
        return {'n': n, **{a: float(d[a][mask].mean()) if n else None
                           for a in ARMS + ('Pair_prior', 'Hybrid_prior')}}

    changes = since(d['switch'])
    repeats = since(d['splice'] & ~d['switch'])
    s = d['label'] == 0
    rows = dict(all=describe(np.ones(len(s), dtype=bool)), S=describe(s), G=describe(~s),
                early=describe((changes >= 0) & (changes < 8)), later=describe(changes >= 8),
                same=describe((repeats >= 0) & (repeats < 8)), intact=describe(s & d['intact']))
    groups = {k: describe(d['group'] == i) for i, k in enumerate(GROUPS, 1)}
    assert sum(g['n'] for g in groups.values()) == rows['intact']['n']
    assert np.all(d['group'].astype(bool) == (s & d['intact']))
    total = rows['all']
    conflict = groups['conflict']
    damage = conflict['G4'] - conflict['S4']
    saved = conflict['G4'] - conflict['Pair']
    return dict(rows=rows, groups=groups, switches=int(d['switch'].sum()),
                repeats=int(d['splice'].sum()-d['switch'].sum()),
                vs_hybrid=total['Hybrid']-total['Pair'], vs_g4=total['G4']-total['Pair'],
                damage=damage, saved=saved, recovery=saved/damage if damage > 0 else None)


def decision(long):
    assert len(long) == 2
    return dict(keep_snapshot=all(c['vs_hybrid'] >= .02 for c in long),
                half_recovered=all(c['damage'] > 0 and c['saved'] >= .5*c['damage'] for c in long),
                stop_short=not any(c['vs_g4'] > 0 for c in long))


def run(base, out, verify):
    probes, train_g, table, nets, counts, parity, inputs = load_base(base)
    cases = {}
    report = dict(inputs=inputs, parity=parity, hazard=HAZARD, seed=2742,
                  storage_bytes=dict(bank=nets['G4'].nbytes, dispatch=table.nbytes,
                                     counts=counts.counts.nbytes+counts.totals.nbytes),
                  cases=cases)
    if verify:
        from check_endings import Audit
        audit = Audit(train_g, probes, table, nets)
    out.mkdir(exist_ok=True, parents=True)
    for scale in (512, 64):
        for first in (0, 1):
            key = f"{scale}-{'SG'[first]}"
            raw, labels, splice = text.stream('SG', probes, scale, first)
            rows = sn.samples(raw)
            d = predictions(frozen(rows, table, nets, counts))
            d.update(geometry(scale, first, labels, splice))
            d['raw'] = np.frombuffer(raw, dtype=np.uint8)
            use = (d['label'] == 0) & d['intact']
            d['group'] = np.zeros(len(rows), dtype=np.uint8)
            d['group'][use] = classify(rows[use], train_g, table)
            case = summarize(d)
            case['stream_sha256'] = text.digest(raw)
            cases[key] = case
            path = out / f'{key}.npz'
            if verify:
                with np.load(path, allow_pickle=False) as archive:
                    assert set(d) == set(archive.files)
                    for name, actual in d.items():
                        np.testing.assert_array_equal(actual, archive[name])
                audit.check(d, key)
            else:
                np.savez_compressed(path, **d)
            print(key, case['rows']['all'], 'recovery', case['recovery'], flush=True)
        if scale == 512:
            report['decision'] = decision(list(cases.values()))
            if report['decision']['stop_short']:
                break
    path = out / 'summary.json'
    if verify:
        assert report == json.loads(path.read_text())
        audit.save(out)
    else:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('Verified' if verify else 'Finished', report['decision'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'verify', 'page'])
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'page':
        from endings_page import page
        page(args.out)
    else:
        torch.set_num_threads(min(4, torch.get_num_threads()))
        run(args.base, args.out, args.action == 'verify')
