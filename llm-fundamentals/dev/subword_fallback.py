"""F407. Reuse the original F400 and F404 long predictions, crossing short views only."""
from pathlib import Path
import sys

import numpy as np

import audit400
import audit404
import fallback_probe as probe
from audit257 import digest, load
from subword_common import observations, write

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00395-subword-fallback.json'
CODE = ('subword_fallback', 'fallback_probe', 'test_subword_fallback', 'audit407',
        'audit257', 'audit400', 'audit404', 'subword_common')
PINS = dict(zip(probe.SOURCES, (
    '10e2738806e356de867ff7ba2e5821327e5397f49b68d6c5aaadbe6e539ac949',
    '9fd4274b5a0dee118a6447d3f72f6e6157a097015bedc1ba7e5357d677aaae14'), strict=True))
eq = np.testing.assert_array_equal


def inputs(root, qualify):
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    cfg = dict(archives=PINS, spec_sha256=digest(SPEC), numpy=np.__version__,
               code={k: digest(HERE/(k+'.py')) for k in CODE})
    data, records, setup = {}, {}, {}
    for s, name, audit in [('400', 'backtrack', audit400), ('404', 'protected', audit404)]:
        p = root/f'exp_00{s}'/('001_'+name)
        assert digest(p/'verified.json') == PINS[s]
        rec = records[s] = load(p/'verified.json')
        assert rec == load(p/'scores.json') and digest(p/'setup.json') == rec['setup']
        assert digest(p/'reads.npz') == rec['raw']['reads']
        setup[s] = load(p/'setup.json')
        for k, h in setup[s]['code'].items():
            assert digest(HERE/(k+'.py')) == h
        data[s] = audit404.read(p/'reads.npz')
        if qualify:
            audit.main(p, root)
    for key in ('f257', 'f258', 'f325', 'f370', 'f376', 'f386', 'f392', 'frozen'):
        assert setup['400'][key] == setup['404'][key]
        cfg[key] = setup['400'][key]
    assert setup['404']['f400'] == PINS['400']
    for k in ('cue', 'coins', 'address', 'sample', 'Suffix', 'Recent', 'Full', 'Located'):
        eq(data['400'][k], data['404'][k], strict=True)
    eq(data['400']['home'][:, :2], data['404']['home'])
    return cfg, data, records


def earlier(data, records):
    a = data['400']
    far = a['cue'] < 128
    eq(np.bincount(a['cue']//64), [128]*3)
    eq(a['Suffix'][:, 0], a['Suffix'][:, 1])
    eq(a['Recent'][far, 0], a['Recent'][far, 1])
    recent, first = probe.win(a['Recent']), data['404']['OldTreeWalk']
    assert recent.sum() == 116 and (recent & first).sum() == 6
    eq(np.flatnonzero(first & ~recent & ~far), [63])
    assert (first & far).sum() == 46 and (recent & ~first).sum() == 110
    counts = probe.Counts(data)
    original = probe.reads(data, original=True)
    eq(probe.win(original['400-Tree-Walk-96-Soft-fixed']), first)
    for tag, scores in original.items():
        s, name, form, length, policy, routing = tag.split('-')
        rec = records[s]['result'][name][form]
        if s == '400':
            expected = rec[policy+('Live' if routing == 'live' else '')]
        else:
            expected = rec[policy][routing]['wins']
            gate = data[s][name+'Accept'][0]
            assert probe.cost(s, form, length, gate, policy) == rec['positions'][policy]
        eq(counts.bands(probe.win(scores)), expected)
    print('Reproduced all archived policies for the common reads and both routes.')
    return len(original)


def main(mode, out, root):
    assert mode in ('preflight', 'run', 'verify')
    pilot = mode == 'preflight'
    cfg, data, records = inputs(root, pilot)
    if pilot:
        out.mkdir(exist_ok=True, parents=True)
        gates = dict(archives=2, pairs=384, diagonals=earlier(data, records),
                     overlap=46, short=256, policies=3, budgets=4, thresholds=probe.controls())
        cfg.update(observations=observations(SPEC, {k: (0, v) for k, v in gates.items()}))
        return write(out/'setup.json', cfg)
    setup = load(out/'setup.json')
    assert all(v['value'] == 0 for v in setup.pop('observations')) and setup == cfg
    pred = probe.reads(data)
    scores = probe.report(data, pred)
    dest = out/'predictions.npz'
    if mode == 'run':
        with dest.open('xb') as f:
            np.savez(f, **pred)
    else:
        stored = audit404.read(dest)
        assert set(stored) == set(pred)
        for k, v in pred.items():
            eq(stored[k], v, strict=True)
    scores.update(setup=digest(out/'setup.json'), raw={'predictions': digest(dest)})
    if mode == 'run':
        write(out/'scores.json', scores)
    else:
        assert scores == load(out/'scores.json')
        write(out/'verified.json', scores)
    print(scores['decision'], scores['tests']['400-Tree-160'], flush=True)


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 4
    main(sys.argv[1], *map(Path, sys.argv[2:]))
