"""F437. Test frozen F436 reading rules on a separate pair of story banks."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from subword_common import HERE, digest, fingerprint, load, observations, stream, write
from subword_countwords import store
from subword_open import reader
import subword_trust as f430
from subword_trust import frozen, ref, pinned
import subword_backoff as f436
import backoff_probe as calc
import backtest_probe as panel

SPEC = HERE.parent/'tasks/00425-subword-backtest.json'
PARENT = '1d1a02a958f96d88336bc59f8c5ea7b49293e4b8d9ccac182637e6d066e50827'
CODE = ('subword_backtest', 'backtest_probe', 'test_subword_backtest', 'audit437')
eq = np.testing.assert_array_equal


def inputs(root):
    cfg, old, paths, dense = f430.inputs(root)
    source = root/'exp_00436/001_backoff'
    assert digest(source/'verified.json') == digest(source/'scores.json') == PARENT
    result = load(source/'verified.json')
    assert digest(source/'setup.json') == result['setup']
    assert digest(source/'records.npz') == result['raw']
    proof = load(source/'setup.json')
    assert all(x == 'success' for x in result['decision'].values())
    parent = root/'exp_00430/001_trust'
    assert proof['f430'] == digest(parent/'verified.json') == f436.PARENT
    assert digest(parent/'setup.json') == load(parent/'verified.json')['setup']
    assert digest(parent/'records.npz') == load(parent/'verified.json')['raw']
    prior = load(parent/'setup.json')
    assert cfg['code'] == prior['code']
    for k in ('f257', 'f258', 'f354', 'f396', 'f411', 'f425', 'weights', 'device', 'torch', 'numpy'):
        assert cfg[k] == prior[k]
    assert all(digest(HERE/(m+'.py')) == v for m, v in proof['code'].items())
    cfg['code'].update(proof['code'])
    cfg['code'].update({m: digest(HERE/(m+'.py')) for m in CODE})
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    cfg.update(f430=proof['f430'], f436=PARENT, cutoffs=result['cutoffs'],
               frozen=prior['frozen'], spec_sha256=digest(SPEC))
    with np.load(parent/'records.npz') as z:
        eq(old['starts'], z['starts'])
        for idx in calc.INDEXES:
            assert calc.limits(z['Cal'+idx+'Margin']) == result['cutoffs'][idx] == proof['cutoffs'][idx]
    d = root/'exp_00257/001_corpus'
    vocab = [bytes.fromhex(x) for x in load(d/'pieces.json')]
    with np.load(root/'exp_00425/001_indirect/records.npz') as z:
        a = panel.choose_stories(stream(d, 'report'), vocab, z['loc'], old['starts'])
    a['letters'] = old['letters']
    return cfg, a, paths, dense


def archive(a, paths, current, check):
    wire = np.empty((2048, 1024), dtype='u1')
    for i, title in enumerate(('Split', 'Practice')):
        writer = pinned.model(paths[title])
        state = frozen(writer)
        wire[i::2] = pinned.base.reader.send(writer.tree, a['source'][i::2], 16)[0]
        assert frozen(writer) == state
        del writer
    a['wire'] = wire
    a['archive'] = pinned.base.reader.receive(current.tree, wire, 16, 3)[1]
    keys = pinned.base.reader.send(current.tree, a['archive'], 16)[1]
    a['keys'] = pinned.project(current, keys).reshape(2048, 4, 128)
    # Match F430's projection batch, retaining just the two real pieces per question.
    batch = np.zeros((8192, 16), a['text'].dtype)
    batch[:2*panel.N] = a['text'][:, 64:96].reshape(-1, 16)
    written = pinned.standalone(current, batch)
    a['query'] = pinned.project(current, written)[:2*panel.N].reshape(-1, 2, 128)
    if check:
        batch[::2] = (batch[::2]+331) % 10000
        varied = pinned.standalone(current, batch)
        eq(varied[1::2], written[1::2])
        assert (varied[::2] != written[::2]).any(1).all()
        good = (a['source'] == a['archive']).all(1).repeat(4)
        direct = pinned.base.reader.send(current.tree, a['source'], 16)[1]
        eq(keys[good], direct[good])


def qualify(lm, a, pilot):
    q, future = a['text'][:, 64:96], a['text'][:, 96:]
    if pilot:
        for x in (a['text'][:32], a['text'][:32, :96], a['text'][:32, 64:]):
            ref.causal(lm, x)
    labels = a['loc']
    off = (labels//1024)*1024+(labels+1) % 1024
    a['Recent'] = ref.price(lm, q, future)
    for field, ids in [('Wrong', off), ('Located', labels)]:
        a[field] = ref.price(lm, np.hstack([a['archive'][ids], q]), future)
    for scope in calc.CONDITIONS:
        winners = panel.rank(q, a['query'], a['archive'], a['keys'], a['letters'], scope == 'Missing')
        a.update({scope+k+'List': v for k, v in winners.items()})
    return panel.qualification(a)


def evaluate(lm, a, cut):
    seen = a['text'][:, 64:96]
    for scope in calc.CONDITIONS:
        for method in calc.INDEXES:
            k = scope+method
            candidates = a[k+'List']
            prices = ref.price(lm, a['archive'][candidates.ravel()], seen.repeat(8, axis=0))
            a[k+'Price'] = prices.reshape(panel.N, 8, 32, 2)
            a[k+'Choice'], a[k+'Margin'] = panel.winner(candidates, a[k+'Price'])
            print(k, 'winner fixed')
    for scope in calc.CONDITIONS:
        for method in calc.INDEXES:
            k = scope+method
            winner = a['archive'][a[k+'Choice']]
            a[k+'Future'] = ref.price(lm, np.hstack((winner, seen)), a['text'][:, 96:])
    report, traces = calc.report(a, cut, 4372)
    a.update(traces)
    return report


@torch.no_grad()
def main(mode, out, root):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.10)
    out.mkdir(exist_ok=True, parents=True)
    pilot, replay = mode == 'preflight', mode == 'verify'
    cfg, a, paths, dense = inputs(root)
    current = pinned.model(paths['Pair'])
    lm = reader('Dense', dense, None, None).requires_grad_(False)
    assert cfg['frozen'] == [frozen(current), frozen(lm)]
    start = time.monotonic()
    archive(a, paths, current, pilot)
    tag = fingerprint(a['wire'])
    seconds = time.monotonic()-start
    cfg['groups'], flags = qualify(lm, a, pilot)
    cfg['inputs'] = {k: fingerprint(v) for k, v in a.items()}
    cfg['short'] = int(a['available'])
    assert cfg['frozen'] == [frozen(current), frozen(lm)]
    setup = out/'setup.json'
    if pilot:
        f430.task.controls()
        calc.controls(calc.bits(a['Recent'][:32]), calc.bits(a['Located'][:32]), np.arange(32) % 2 == 0)
        cfg['observations'] = observations(SPEC, dict(
            windows=(0, panel.N), archive=(int(not flags['archive']), 4),
            search=(int(not flags['search']), 4), useful=(int(not flags['useful']), 4),
            causal=(0, 32), cutoffs=(0, 4), decision=(0, 6)))
        for row in cfg['groups']:
            print(row)
        write(setup, cfg)
        assert all(flags.values()), 'Stop on failed controls'
        return
    proof = load(setup)
    assert all(x['value'] == 0 for x in proof.pop('observations'))
    assert all(flags.values()) and cfg == proof
    tic = time.monotonic()
    report = evaluate(lm, a, cfg['cutoffs'])
    elapsed = time.monotonic()-tic
    assert fingerprint(a['wire']) == tag and cfg['frozen'] == [frozen(current), frozen(lm)]
    report.update(raw=store(out, 'records', a, replay)[0], setup=digest(setup))
    if replay:
        assert load(out/'scores.json') == report
    else:
        write(out/'resources.json', dict(archive=seconds, scoring=elapsed, peak=torch.cuda.max_memory_reserved()))
    write(out/('verified.json' if replay else 'scores.json'), report)
    print(report['decision'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
