"""F527. Compare changing the total trust, assigning weights and simplifying the scorer."""
from pathlib import Path
import sys

import numpy as np
import torch

import recsa_assignment_rules as rules
import recsa_assignment_stats as stats
import recsa_utility as earlier
from subword_common import HERE, digest, fingerprint, load, observations, vector, write

SPEC = HERE.parent/'tasks/00515-recsa-assignment.json'
MODULES = ('recsa_assignment', 'recsa_assignment_rules', 'recsa_assignment_stats',
           'test_recsa_assignment', 'audit527')
PIN = 'dbf04b6e5872089def2cf173b9c28f87747a47c9523c5d8b3cfc0610cad59e47'
PANELS = (386, 478)
eq = np.testing.assert_array_equal


def setup(root):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    src = root/'exp_00524/001_utility'
    r = load(src/'verified.json')
    assert r == load(src/'scores.json') and digest(src/'verified.json') == PIN
    assert digest(src/'setup.json') == r['setup']
    parent = load(src/'setup.json')
    for k, sha in parent['code'].items():
        assert digest(HERE/(k+'.py')) == sha
    for k, sha in r['raw'].items():
        assert digest(src/(k+'.npz')) == sha
    assert r['decision'] == 'success' and r['objective'] == 'success'
    path = src/'Utility.pt'
    assert digest(path) == r['training']['Utility']['weights']
    base = earlier.model.start()
    base.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    base.eval().requires_grad_(False)
    _, panels, _, docs = earlier.data.inputs(root)
    assert docs == parent['docs']
    x, mu, scale = earlier.design(panels)
    with np.load(src/'training.npz') as train:
        eq(mu, train['mean'])
        eq(scale, train['scale'])
        eq(train['order'], earlier.model.schedule(len(x[376])))
        fit = {k: train[k] for k in ('order', 'future')}
    # Rebuild each initial allocation from only its two visible price traces.
    weights = {k: earlier.model.predict(base, v) for k, v in x.items()}
    for k in PANELS:
        with np.load(src/f'{k}-prior.npz') as old:
            eq(weights[k], old['Utility'])
            eq(rules.collapse(weights[k]), old['One'])
    cfg = dict(code={**parent['code'], **{m: digest(HERE/(m+'.py')) for m in MODULES}},
               spec_sha256=digest(SPEC), f524=PIN, numpy=np.__version__,
               torch=str(torch.__version__), documents=docs,
               orientation={str(k): fingerprint(v) for k, v in weights.items()})
    return cfg, src, panels, x, fit, weights


def pairing(a):
    return rules.pair_rows(a['ask'], a['present'], a['shard'])


def qualify(cfg, src, panels, x, fit, weights):
    from test_recsa_assignment import checks
    checks()
    model, history = rules.train(x[376], fit['future'], fit['order'], True)
    assert vector(model).numel() == 43 and np.isfinite(history).all() and history[0, 2] > 0
    cfg['pilot'] = history[0].tolist()
    controls = cfg['controls'] = {}
    for k in PANELS:
        a = panels[k]
        ix, pairs, donor = pairing(a)
        assigned = weights[k]
        eq(a['target'][ix[0]], a['target'][ix[1]])
        with np.load(src/f'{k}-reads.npz') as ref:
            for label, w in [('Utility', assigned), ('One', rules.collapse(assigned))]:
                delta = a['suffix']-earlier.model.issued(w, ref['read'])
                eq(delta, ref[label])
        winner = assigned[:, 1:].argmax(1)
        changed = rules.ordered(rules.ordered(assigned, winner)[donor], winner)
        eq(changed[:, 0], assigned[donor, 0])
        eq(changed[:, 1:].argmax(1), winner)
        assert (a['suffix']-a['located']).mean() >= .02
        prior = earlier.model.predict(model, x[k])
        swap = earlier.model.predict(model, x[k].flip(1))
        np.testing.assert_allclose(prior, swap[:, [0, 2, 1]], rtol=0, atol=1.e-12)
        controls[str(k)] = dict(groups=pairs.shape[0], pairs=len(donor)//4,
                                donor=fingerprint(donor), archive=fingerprint(assigned))
    cfg['observations'] = observations(SPEC, dict(archives=(0, 9), paired=(0, 3), prior=(0, 4),
            solver=(0, 3), exchange=(0, 2), linear=(0, 1), decisions=(0, 5)))


def study(out, src, panels, x, fit, weights, verify):
    constants = rules.fixed(weights[376], panels[376]['rank'], fit['future'])
    summary = {b: {k: dict(weights=w.tolist(), derivatives=d.tolist()) for k, (w, d) in table.items()}
               for b, table in constants.items()}
    model, log = rules.train(x[376], fit['future'], fit['order'])
    assert np.isfinite(log).all()
    fitted = dict(weight=model.map.weight.numpy(), bias=model.map.bias.numpy(), trace=log)
    raw = dict(learning=earlier.save(out/'learning.npz', fitted, verify))
    initial = {}
    for n in PANELS:
        a = panels[n]
        ix, pairs, donor = pairing(a)
        linear = earlier.model.predict(model, x[n])
        choices = {}
        saved = dict(linear=linear, donor=donor, strata=pairs, ix=ix)
        for budget in rules.BUDGETS:
            w = rules.assign(weights[n], linear, a['rank'], donor, constants, budget)
            choices[budget] = w
            saved.update({budget+k: p for k, p in w.items()})
        raw[str(n)+'-initial'] = earlier.save(out/f'{n}-initial.npz', saved, verify)
        initial[n] = (ix, pairs, choices)
    print('Saved constants, terminal linear scorer and all priors.', flush=True)
    results = {}
    for n in PANELS:
        ix, pairs, choices = initial[n]
        with np.load(src/f'{n}-reads.npz') as ref:
            read = ref['read']
        scores = {}
        for budget in rules.BUDGETS:
            report = stats.measure(panels[n], choices[budget], read, ix, pairs, budget)
            results.setdefault(str(n), {})[budget] = report
            for k, p in choices[budget].items():
                scores[budget+k] = read[:, 0]-earlier.model.issued(p, read)
            print(n, budget, report['decision'], report['linear'], report['effects'], flush=True)
        raw[str(n)+'-gain'] = earlier.save(out/f'{n}-gain.npz', scores, verify)
    decisions = {k: {b: v[k] for b, v in results['386'].items()} for k in ('decision','linear')}
    return dict(raw=raw, constants=summary, evaluation=results, **decisions)


def main(mode, out, root):
    cfg, *args = setup(root)
    path = out/'setup.json'
    out.mkdir(exist_ok=True, parents=True)
    if mode == 'preflight':
        qualify(cfg, *args)
        write(path, cfg)
        print('Verified F524 costs, prices, cohorts, linear gradient, controls and paired assignments.')
        return
    setup_doc = load(path)
    assert all(setup_doc[k] == v for k, v in cfg.items())
    assert not any(o['value'] for o in setup_doc['observations'])
    result = study(out, *args, mode == 'verify')
    result['setup'] = digest(path)
    if mode == 'verify':
        assert result == load(out/'scores.json')
    write(out/('verified.json' if mode == 'verify' else 'scores.json'), result)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
