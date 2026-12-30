"""F404. Two older records in the index, latest 160 subwords guaranteed at prediction."""
from pathlib import Path
import sys

import numpy as np
import torch

import protectrecent_probe as task
import subword_backtrack as previous
from subword_common import HERE, bind, digest, fingerprint, load, observations, write
from subword_countwords import store

SPEC = HERE.parent/'tasks/00392-subword-protected.json'
CODE = previous.MODULES + ['protectrecent_probe', 'subword_protectrecent',
                           'test_subword_protectrecent', 'audit404']
eq = np.testing.assert_array_equal


def inputs(root):
    initial = previous.inputs(root)
    prev, lm, model, letters, rules, old, prior, pairs, labels, cue, bg, layout = initial
    history = root/'exp_00400/001_backtrack'
    source = load(history/'setup.json')
    assert source.pop('observations') and source == prev
    result = load(history/'verified.json')
    assert result == load(history/'scores.json') and result['setup'] == digest(history/'setup.json')
    assert result['raw']['reads'] == digest(history/'reads.npz')
    with np.load(history/'reads.npz') as z:
        before = dict(z)
    for key, value in layout.items():
        eq(before[key], value)
    eq(cue, before['cue'])
    eq(np.bincount(cue//64), [128]*3)
    eq(np.flatnonzero(pairs[:, 0] != pairs[:, 1]), 288*task.ROWS+cue)
    for key, value in previous.task.describe(before).items():
        assert result[key] == value
    prior_wins = task.win(previous.task.selected(before, 'Tree', 'Walk', 'Soft', False))
    # F400 won 46 older examples and one extra near example missed by Recent.
    recent = task.win(before['Recent'])
    assert prior_wins.sum() == 53 and (prior_wins & recent).sum() == 6
    assert (prior_wins & (cue < 128)).sum() == 46
    eq(np.flatnonzero(prior_wins & ~recent & (cue >= 128)), [63])

    # F400 reserved F376 fillers 768 and 769 for padding after the 256 pilot rows.
    width = root/'exp_00376/001_width'
    end = 256+770+task.COUNT
    rows = load(old/'rows.json')['names']
    docs = [r['doc'] for j, r in enumerate(rows) if j % 136 >= 8]
    docs.extend(r['doc'] for r in load(prior/'rows.json')['fill'][256:])
    docs.extend(r['doc'] for r in load(width/'rows.json')['fill'][256:end])
    assert len(docs) == len(set(docs)) == task.COUNT+23808+2
    with np.load(width/'panel.npz') as z:
        extra = z['fill'][end-task.COUNT:end]
    backgrounds = np.vstack([bg[:-2], extra, bg[-2:]])
    config = task.schedule(layout)
    cfg = bind(root/'exp_00257/001_corpus', SPEC, CODE)
    cfg.update({k: v for k, v in prev.items() if k.startswith('f')})
    cfg.update(f400=digest(history/'verified.json'),
               layout={k: fingerprint(v) for k, v in config.items()}, extra=fingerprint(extra))

    a = dict(**config, cue=cue, OldTreeWalk=prior_wins,
             **previous.baselines(old, lm, pairs, labels, cue))
    for key in ('Suffix', 'Located', 'Recent', 'Full'):
        eq(a[key], before[key])
    print('F325 and F400 replicated. All 24,194 source and filler documents distinct.', flush=True)
    for swap in (0, 1):
        original = previous.task.placement(layout, pairs, bg, swap)
        bank, query = task.placement(config, pairs, backgrounds, swap)
        original[layout['home'][:, 2]] = extra
        eq(bank, original)
        addr = config['address']
        eq(bank[addr][np.argsort(addr)], bank[:task.SIZE])
        eq(query, pairs[task.ROWS, config['coins'] ^ swap, 128:224])
        eq(bank[config['home']].reshape(task.COUNT, -1),
           pairs[task.ROWS, config['coins'] ^ swap, :128])
    return cfg, lm, model, letters, rules, prior, pairs, labels, backgrounds, config, a


def check(lm, letters, rules, prior, pairs, labels, bg, config, a):
    previous.previous(prior, lm, letters, rules)
    task.controls()
    bank, q = task.placement(config, pairs, bg, 0)
    bank2, q2 = task.placement(config, pairs, bg, 1)
    near = a['cue'] >= 128
    eq((bank[config['home']] != bank2[config['home']]).sum((1, 2)), ~near)
    eq((bank != bank2).sum(), 256)
    eq((q != q2).sum(1), near)
    paths = task.paths(config['home'][:, 1], config['sample'])
    prompts = task.intervention(paths['Walk'], bank, pairs, config['home'])
    eq(prompts, pairs)
    eq(previous.ref.names(lm, prompts.reshape(-1, 288), labels), a['Full'])
    missing = task.intervention(config['sample'][:, :2], bank, pairs, config['home'])
    eq((missing[:, 0] != missing[:, 1]).sum(1), near)
    return dict(sources=5, queries=len(pairs), baselines=5, prior=32, chronology=len(pairs),
                causal=2, thresholds=5)


def read(lm, model, letters, rules, pairs, labels, bg, config, cue, swap):
    bank, query = task.placement(config, pairs, bg, swap)
    # No pair information, answer labels, chronology or source positions enter rank or price.
    b = previous.routes(lm, model, letters, rules, bank, config['address'], query)
    b.update(Query=query, Bank=bank)
    for name in task.SEARCH:
        for mode, path in task.paths(b[name+'AnchorTime'], config['sample']).items():
            prompt = task.intervention(path, bank, pairs, config['home'])
            n = 64*path.shape[1]
            eq(prompt[:, :, n:], pairs[:, :, 128:])
            old = task.visibility(path, config['home'], cue//64)
            eq((prompt[:, 0, :n] != prompt[:, 1, :n]).sum(1), old)
            eq((prompt[:, 0] != prompt[:, 1]).sum(1), old | (cue >= 128))
            # At the coin spelling, the long input is exactly the live route.
            eq(prompt[task.ROWS, config['coins'] ^ swap, :n], bank[path].reshape(task.COUNT, n))
            b[name+mode] = previous.ref.names(lm, prompt.reshape(2*task.COUNT, -1), labels)
            b[name+mode+'Path'] = path
        print(name, swap, 'scored', flush=True)
    return b


@torch.no_grad()
def main(mode, out, root):
    torch.set_float32_matmul_precision('highest')
    out.mkdir(exist_ok=True, parents=True)
    cfg, lm, model, letters, rules, prior, pairs, labels, bg, config, a = inputs(root)
    setup = out/'setup.json'
    if mode == 'preflight':
        gates = check(lm, letters, rules, prior, pairs, labels, bg, config, a)
        assert previous.ref.old.frozen((lm, model)) == cfg['frozen']
        cfg['observations'] = observations(SPEC, {k: (0, v) for k, v in gates.items()})
        return write(setup, cfg)
    recorded = load(setup)
    assert recorded.pop('observations') and recorded == cfg
    both = [read(lm, model, letters, rules, pairs, labels, bg, config, a['cue'], j)
            for j in (0, 1)]
    a.update({k: np.stack([b[k] for b in both]) for k in both[0]})
    assert previous.ref.old.frozen((lm, model)) == cfg['frozen']
    result = task.describe(a)
    verify = mode == 'verify'
    result.update(setup=digest(setup), raw={'reads': store(out, 'reads', a, verify)[0]})
    if verify:
        assert result == load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'), result)
    print(result['tests'], flush=True)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
