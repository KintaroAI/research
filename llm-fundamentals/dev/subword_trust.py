"""F430. Combine equal-slot lists, calibrate refusal elsewhere and score held continuations."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from subword_common import HERE, digest, fingerprint, load, observations, stream, write
from subword_countwords import store
from subword_open import reader
import subword_indirect as ref
from subword_indirect import pinned
from subword_vintages import SOURCES
import trust_panel as task
import trust_score as score

SPEC = HERE.parent/'tasks/00418-subword-trust.json'
PARENT = '6f3081ea1a409d67b0161d130e757e055fcb2edd900aae2064d985b2b6583590'
MODULES = ('subword_vintages', 'vintage_probe', 'subword_trust', 'trust_panel', 'trust_score',
           'test_subword_trust', 'audit430')
N = task.N
eq = np.testing.assert_array_equal


def inputs(root):
    old = root/'exp_00425/001_indirect'
    corpus = root/'exp_00257/001_corpus'
    dense = root/'exp_00258/001_dense'
    assert digest(old/'verified.json') == digest(old/'scores.json') == PARENT
    result, prior = load(old/'verified.json'), load(old/'setup.json')
    assert digest(old/'setup.json') == result['setup']
    assert digest(old/'records.npz') == result['raw']
    assert digest(corpus/'verified.json') == prior['f257']
    assert digest(dense/'verified.json') == prior['f258']
    assert digest(dense/'terminal.pt') == load(dense/'verified.json')['training']['weights']
    assert digest(corpus/'report.bin') == load(corpus/'verified.json')['splits']['report']['sha']
    assert digest(corpus/'pieces.json') == load(corpus/'setup.json')['artifacts']['pieces.json']
    assert load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    cfg = dict(f425=PARENT, f257=prior['f257'], f258=prior['f258'],
               code=prior['code'].copy(), weights={}, device=torch.cuda.get_device_name(),
               torch=str(torch.__version__), numpy=np.__version__, spec_sha256=digest(SPEC))
    assert cfg['device'] == prior['device'] and '4090' in cfg['device']
    for name, sha in cfg['code'].items():
        assert digest(HERE/(name+'.py')) == sha
    cfg['code'].update({k: digest(HERE/(k+'.py')) for k in MODULES})

    paths = {}
    for n, arm in [(354, 'Split'), (396, 'Practice'), (411, 'Pair')]:
        topic, sha = SOURCES[n]
        loc = root/f'exp_{n:05d}'/('001_'+topic)
        assert digest(loc/'verified.json') == sha
        cfg['f'+str(n)] = sha
        path = paths[arm] = loc/(arm+'.pt')
        value = cfg['weights'][arm] = digest(path)
        assert value == load(loc/'verified.json')['training'][arm]['weights']
    assert cfg['weights']['Pair'] == prior['writer']
    words = [bytes.fromhex(x) for x in load(corpus/'pieces.json')]
    with np.load(old/'records.npz') as z:
        block = z['loc']
        assert fingerprint(block) == prior['inputs']['loc']
    data = task.windows(stream(corpus, 'report'), words, block)
    return cfg, data, paths, dense


def frozen(net):
    assert not net.training and not any(p.requires_grad or p.grad is not None for p in net.parameters())
    return pinned.base.state(net)


def archive(a, paths, current, check):
    x = a['text'][:, :64].copy()
    wire = np.empty((2*N, 1024), 'u1')
    for j, arm in enumerate(('Split', 'Practice')):
        writer = pinned.model(paths[arm])
        state = frozen(writer)
        wire[j::2] = pinned.base.reader.send(writer.tree, x[j::2], 16)[0]
        assert frozen(writer) == state
        del writer
    a['wire'] = wire
    a['archive'] = pinned.base.reader.receive(current.tree, wire, 16, 3)[1]
    parts = pinned.base.reader.send(current.tree, a['archive'], 16)[1]
    a['keys'] = np.vstack([pinned.project(current, packet)
                          for packet in np.split(parts, 2)]).reshape(-1, 4, 128)
    observed = a['text'][:, 64:96].copy().reshape(-1, 16)
    messages = pinned.standalone(current, observed)
    a['query'] = pinned.project(current, messages).reshape(-1, 2, 128)
    if check:
        observed[::2] = (observed[::2]+331) % 10000
        altered = pinned.standalone(current, observed)
        eq(messages[1::2], altered[1::2], strict=True)
        assert np.any(messages[::2] != altered[::2], axis=1).all()
        # A key rebuilt from an intact read must equal the direct current key.
        good = (x == a['archive']).all(1)
        direct = pinned.base.reader.send(current.tree, x, 16)[1]
        eq(parts[good.repeat(4)], direct[good.repeat(4)], strict=True)


def banks(a, adjacent):
    return task.lists(a['query'], a['text'][:, 64:96], a['keys'], a['archive'], a['letters'], adjacent)


def qualify(lm, a, check):
    q, future = a['text'][:, 64:96], a['text'][:, 96:]
    wrong = np.roll(np.arange(2*N).reshape(4, 1024), -1, axis=1).ravel()
    if check:
        ref.causal(lm, a['text'][:32, 64:])
        ref.causal(lm, a['text'][:32, :96])
        ref.causal(lm, a['text'][:32])
    a['Recent'] = ref.price(lm, q, future)
    a['Located'] = ref.price(lm, np.hstack([a['archive'], q]), future)
    a['Wrong'] = ref.price(lm, np.hstack([a['archive'][wrong], q]), future)
    return task.qualification(a, banks(a, False))


def decide(lm, lists, archive, observed):
    """No future or target addresses are passed to calibration or selection."""
    x, y = archive[lists.ravel()], observed.repeat(8, 0)
    price = ref.price(lm, x, y).reshape(N, 8, 32, 2)
    winner, margin = task.choose(lists, price)
    return dict(List=lists, Price=price, Choice=winner, Margin=margin)


def evaluate(lm, a):
    missing = banks(a, True)
    q = a['text'][:, 64:96]
    for method in task.POLICIES:
        fit = decide(lm, missing[method][:N], a['archive'], q[:N])
        a.update({'Cal'+method+k: v for k, v in fit.items()})
        a[method+'Cutoff'] = np.array(task.calibrate(fit['Margin']))
        print(method, 'threshold', float(a[method+'Cutoff']), flush=True)

    # Calibration is fixed. Present and missing go through the identical procedure.
    for scope, index in [('Present', banks(a, False)), ('Missing', missing)]:
        for method in task.POLICIES:
            result = decide(lm, index[method][N:], a['archive'], q[N:])
            a.update({scope+method+k: v for k, v in result.items()})
            print(scope, method, 'choices fixed', flush=True)
    future = a['text'][N:, 96:]
    for scope in score.SCOPES:
        for method in task.POLICIES:
            key = scope+method
            old = a['archive'][a[key+'Choice']]
            a[key+'Future'] = ref.price(lm, np.hstack([old, q[N:]]), future)


@torch.no_grad()
def main(mode, out, root):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.10)
    out.mkdir(exist_ok=True, parents=True)
    pilot, replay = mode == 'preflight', mode == 'verify'
    setup = out/'setup.json'
    cfg, a, paths, dense = inputs(root)
    current = pinned.model(paths['Pair'])
    lm = reader('Dense', dense, None, None).requires_grad_(False)
    cfg['frozen'] = [frozen(current), frozen(lm)]
    assert cfg['frozen'] == load(root/'exp_00425/001_indirect/setup.json')['state']
    start = time.monotonic()
    archive(a, paths, current, pilot)
    saved = fingerprint(a['wire'])
    written = time.monotonic()-start
    print('Archives written', round(written, 2), flush=True)
    cfg['groups'], flags = qualify(lm, a, pilot)
    cfg['arrays'] = {k: fingerprint(v) for k, v in a.items()}
    assert cfg['frozen'] == [frozen(current), frozen(lm)]
    if pilot:
        task.controls()
        score.controls()
        cfg['observations'] = observations(SPEC, dict(
            windows=(0, 4096), archives=(int(not flags['read']), 8), search=(int(not flags['search']), 8),
            opportunity=(int(not flags['useful']), 8), causal=(0, 32), choices=(0, 4), thresholds=(0, 6)))
        for g in cfg['groups']:
            print(g)
        write(setup, cfg)
        assert all(flags.values()), 'Stop before qualifying the refusal rule'
        return
    initial = load(setup)
    assert all(v['value'] == 0 for v in initial.pop('observations')) and all(flags.values())
    assert cfg == initial
    start = time.monotonic()
    evaluate(lm, a)
    elapsed = time.monotonic()-start
    assert cfg['frozen'] == [frozen(current), frozen(lm)] and fingerprint(a['wire']) == saved
    result = score.report(a)
    result.update(raw=store(out, 'records', a, replay)[0], setup=digest(setup))
    if replay:
        assert load(out/'scores.json') == result
    else:
        write(out/'resources.json', dict(archive=written, evaluation=elapsed,
                                         peak=torch.cuda.max_memory_reserved()))
    write(out/('verified.json' if replay else 'scores.json'), result)
    print('List', result['decision'], 'refusal', result['secondary'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
