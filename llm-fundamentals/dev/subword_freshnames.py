"""F413. One held-apart replication of F407's two fallback lengths on open edits."""
from pathlib import Path
import sys

import numpy as np
import torch

import audit407
import freshnames_check as check
import freshnames_probe as task
import subword_backtrack as source
from subword_common import HERE, bind, digest, fingerprint, load, observations, write
from subword_countwords import store

SPEC = check.panel.SPEC
CODE = sorted(set(source.MODULES) | {'fallback_probe', 'audit407', 'freshnames_probe',
                                   'subword_freshnames', 'test_subword_freshnames', 'audit413',
                                   'freshnames_check', 'freshnames_panel'})
PIN = 'ed3b45d92e3b898ffbb04b8415b80fbd90eedf60a202c51f621ca4a0d5960219'
eq = np.testing.assert_array_equal


def inputs(out, root, pilot):
    check.checked(out)
    pre = load(out/'qualified.json')
    assert pre['source'] == digest(out/'source.json') and pre['names'] == 216 and pre['fill'] == 24002
    for k, h in pre['code'].items():
        assert digest(HERE/(k+'.py')) == h
    p = root/'exp_00407/001_fallback'
    assert digest(p/'verified.json') == PIN
    assert digest(p/'setup.json') == load(p/'verified.json')['setup']
    old = load(p/'setup.json')
    if pilot:
        audit407.main(p, root)
        score = load(p/'verified.json')['tests']['400-Tree-160']
        eq(score['wins'], [115, 25, 23])
        assert score['retained'] == 114 and sum(score['recovered']) == 45
    cfg0, lm, model, letters, rules, _, prior, *_ = source.inputs(root)
    baseline = root/'exp_00400/001_backtrack'
    assert digest(baseline/'verified.json') == old['archives']['400']
    assert digest(baseline/'setup.json') == load(baseline/'verified.json')['setup']
    earlier = load(baseline/'setup.json')
    assert earlier.pop('observations') and earlier == cfg0
    cfg = bind(root/'exp_00257/001_corpus', SPEC, CODE)
    for k in ('f257', 'f258', 'f325', 'f370', 'f376', 'f386', 'f392', 'frozen'):
        assert old[k] == cfg0[k]
        cfg[k] = old[k]
    layout = task.schedule()
    cfg.update(f400=old['archives']['400'], f407=PIN, source=pre['source'],
               qualified=digest(out/'qualified.json'), layout={k: fingerprint(v) for k, v in layout.items()})
    keep = ((np.arange(216) % 72) < 8) == pilot
    with np.load(out/'panel.npz', allow_pickle=False) as z:
        pairs, labels, bg = z['context'][keep], z['answers'][keep], z['fill']
    rows = load(out/'rows.json')['names']
    cue = np.array([287-r['gap'] for r in rows])[keep]
    diff = pairs[:, 0] != pairs[:, 1]
    eq(diff.sum(1), np.ones(len(pairs)))
    eq(diff.argmax(1), cue)
    eq(np.bincount(cue//64), [len(pairs)//3]*3)
    eq(pairs[:, 0, 192:], pairs[:, 1, 192:])
    return cfg, lm, model, letters, rules, prior, pairs, labels, bg, cue, layout


def controls(lm, pairs, labels, cue):
    rows = pairs.reshape(-1, 288)
    located = source.ref.probe.select(*source.ref.probe.split(rows), np.repeat(cue//64, 2))
    prompts = dict(Recent=rows[:, 128:], Suffix=rows[:, 192:], Located=located, Full=rows)
    out = {k: source.ref.names(lm, x, labels) for k, x in prompts.items()}
    eq(out['Suffix'][:, 0], out['Suffix'][:, 1])
    eq(out['Recent'][cue < 128, 0], out['Recent'][cue < 128, 1])
    assert not task.frozen.win(out['Suffix']).any()
    return out


def qualify(lm, letters, rules, prior, pairs, labels, bg, cue):
    source.previous(prior, lm, letters, rules)
    assert len(pairs) == 24
    refs = controls(lm, pairs, labels, cue)
    pilot = {k: task.frozen.win(scores).reshape(3, 8).sum(1).tolist() for k, scores in refs.items()}
    print('Pilot near, middle, far wins', pilot, flush=True)
    assert min(pilot['Located']) >= 2
    home = np.arange(72).reshape(-1, 3)
    bank = np.vstack([pairs[:, 0, :192].reshape(-1, 64), bg[:72]])
    sample = np.arange(72, 144).reshape(-1, 3)
    paths = task.walk.paths(home[:, 2], sample)
    prompt = task.intervention(bank, paths['Walk'], pairs, home)
    eq(prompt, pairs)
    eq(source.ref.names(lm, prompt.reshape(-1, 288), labels), refs['Full'])
    missing = task.intervention(bank, sample, pairs, home)
    eq(missing[:, 0], missing[:, 1])
    y = source.ref.names(lm, missing.reshape(-1, 288), labels)
    eq(y[:, 0], y[:, 1])
    assert not task.frozen.win(y).any()
    checks = dict(archives=3, pairs=216, background=len(bg), original=32, located=3,
                  suffix=len(cue), known=len(cue), policies=3, visibility=2, thresholds=task.controls())
    return pilot, observations(SPEC, {k: (0, v) for k, v in checks.items()})


def read(lm, model, letters, rules, pairs, labels, bg, cue, layout, refs, swap):
    bank = task.placement(layout, pairs, bg, swap)
    addr = layout['address']
    eq(bank[addr][np.argsort(addr)], bank[:task.SIZE])
    query = pairs[:, 0, 192:].copy()
    # The frozen selector never receives the candidate names, pair, cue position or source markers.
    b = source.routes(lm, model, letters, rules, bank, addr, query)
    b.update(Bank=bank, Query=query)
    home = layout['home']
    known = task.walk.paths(home[:, 2], layout['sample'])['Walk']
    full = task.intervention(bank, known, pairs, home)
    eq(full, pairs)
    eq(source.ref.names(lm, full.reshape(-1, 288), labels), refs['Full'])
    rows = np.arange(task.N)
    target = home[rows, cue//64]
    for name in task.frozen.SEARCHES:
        paths = task.walk.paths(b[name+'AnchorTime'], layout['sample'])
        for mode in task.frozen.MODES:
            path = paths[mode]
            prompt = task.intervention(bank, path, pairs, home)
            reached = (path == target[:, None]).any(1)
            eq((prompt[:, 0] != prompt[:, 1]).sum(1), reached)
            eq(prompt[rows, layout['coins'] ^ swap, :-96], bank[path].reshape(task.N, -1))
            y = source.ref.names(lm, prompt.reshape(2*task.N, -1), labels)
            eq(y[~reached, 0], y[~reached, 1])
            b[name+mode] = y
            b[name+mode+'Path'] = path
        print(name, swap, 'read all three controls', flush=True)
    return b


@torch.no_grad()
def main(mode, out, root):
    torch.set_float32_matmul_precision('highest')
    pilot = mode == 'preflight'
    cfg, lm, model, letters, rules, prior, pairs, labels, bg, cue, layout = inputs(out, root, pilot)
    path = out/'setup.json'
    if pilot:
        values, checks = qualify(lm, letters, rules, prior, pairs, labels, bg, cue)
        assert source.ref.old.frozen((lm, model)) == cfg['frozen']
        return write(path, dict(**cfg, pilot=values, observations=checks))
    initial = load(path)
    assert initial.pop('observations') and initial.pop('pilot') and initial == cfg
    a = dict(cue=cue, **layout, **controls(lm, pairs, labels, cue))
    both = [read(lm, model, letters, rules, pairs, labels, bg, cue, layout, a, j) for j in (0, 1)]
    a.update({k: np.stack([b[k] for b in both]) for k in both[0]})
    assert source.ref.old.frozen((lm, model)) == cfg['frozen']
    report = task.score(a)
    verify = mode == 'verify'
    report.update(setup=digest(path), raw={'reads': store(out, 'reads', a, verify)[0]})
    if verify:
        assert report == load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'), report)
    print(report['decision'], report['tests'], flush=True)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
