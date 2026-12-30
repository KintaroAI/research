"""F422. CPU replay of candidate costs on F417's fixed and partially readable archive."""
from pathlib import Path
import sys
import time

import numpy as np
from audit257 import digest, load
import subword_datecal as parent
import openquota_probe as probe


HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00410-subword-openquota.json'
SOURCE = 'c5947d21bc9fb98e2b7cfa7337f9796175c1439e2727319c827f4c1276b0af84'
MODULES = ('subword_openquota', 'openquota_probe', 'test_subword_openquota', 'audit422')


def inputs(root):
    cfg, ids, raw, _ = parent.inputs(root)
    src = root/'exp_00419/001_datecal'
    assert digest(src/'verified.json') == digest(src/'scores.json') == SOURCE
    report = load(src/'verified.json')
    assert report['setup'] == digest(src/'setup.json')
    old = load(src/'setup.json')
    assert all(cfg[k] == old[k] for k in cfg)
    assert report['raw'] == digest(src/'winners.npz')
    with np.load(src/'winners.npz') as z:
        anchors = {k: z[k] for k in ('Raw', 'Standard', 'Refresh', 'BestOld', 'BestMiddle')}
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    cfg.update(f419=SOURCE, spec_sha256=digest(SPEC))
    cfg['code'].update({k: digest(HERE/(k+'.py')) for k in MODULES})
    return cfg, ids, raw, anchors


def main(mode, out, root):
    out.mkdir(exist_ok=True, parents=True)
    pilot, replay = mode == 'preflight', mode == 'verify'
    setup = out/'setup.json'
    cfg, ids, raw, anchors = inputs(root)
    if pilot:
        probe.controls()
    start = time.monotonic()
    data = probe.run(ids, raw, anchors, pilot)
    elapsed = time.monotonic()-start
    cfg.update(probe.check_references(data))
    if pilot:
        groups = dict(records=len(ids), banks=4, anchors=data['Raw'].size, exact=cfg['unique'],
                      damaged=data['Text'][0].size, candidates=len(probe.BUDGETS), rules=5)
        observations = []
        gates = load(SPEC)
        for stage in ('input', 'control', 'measurement'):
            for test in gates[stage]:
                name = test['group']
                count = groups.pop(name)
                assert count >= test['min_count']
                observations.append(dict(group=name, metric='errors', value=0, count=count))
        assert not groups
        parent.write(setup, dict(**cfg, observations=observations))
        print('Top one anchors', cfg['anchors'], 'exact', cfg['text'], 'displaced', cfg['cycled'])
        return
    ref = load(setup)
    assert all(x['value'] == 0 for x in ref.pop('observations')) and cfg == ref
    results = out/'choices.npz'
    if replay:
        with np.load(results) as z:
            assert set(z.files) == set(data)
            for name, a in data.items():
                np.testing.assert_array_equal(a, z[name], strict=True)
    else:
        with results.open('xb') as f:
            np.savez(f, **data)
        parent.write(out/'resources.json', dict(scoring=elapsed))
    report = probe.summary(data, ids, raw['Pair'])
    report.update(setup=digest(setup), raw=digest(results))
    if replay:
        assert report == load(out/'scores.json')
    parent.write(out/('verified.json' if replay else 'scores.json'), report)
    for policy in probe.POLICIES:
        for n in probe.BUDGETS:
            tag = policy+str(n)
            print(tag, {v: [report['views'][tag+v+d]['top'] for d in probe.DATES]
                        for v in ['Key', 'Literal']})
    print('Balanced eight', report['decision'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
