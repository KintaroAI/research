"""F301. Search independently, then reopen chronological details for a frozen reader."""
from pathlib import Path
import sys

import numpy as np
import torch

from adapt_writer import Writer
import prefix_adapter
import prefix_probe
import retrieve_probe as probe
import subword_open as base
from subword_common import HERE, bind, digest, fingerprint, load, observations, stream, write
from subword_consequence import frozen_hash, key_wire

SPEC = HERE.parent/'tasks/00289-subword-retrieve.json'
MODULES = ['subword_retrieve', 'retrieve_probe', 'test_subword_retrieve', 'audit301',
           'prefix_adapter', 'prefix_probe', 'adapt_writer', 'subword_consequence',
           'subword_codec', 'subword_tree', 'subword_open', 'subword_precision',
           'subword_recursion', 'subword_dense', 'subword_return', 'subword_contrast',
           'subword_bits', 'subword_binary', 'trit_wire', 'audit280']


def inputs(f257, f258, f263, f284, f289, f293):
    """Authenticate the exact upstream ingredients used below, including the new writer."""
    meta = bind(f257, SPEC, MODULES)
    assert '4090' in meta['device'] and torch.get_float32_matmul_precision() == 'highest'
    for i, p in [(258, f258), (263, f263), (284, f284), (289, f289), (293, f293)]:
        setup = load(p/'setup.json')
        r = load(p/'verified.json')
        assert r == load(p/'scores.json')
        assert digest(p/'setup.json') == (r['training']['setup'] if i == 258 else r['setup'])
        for origin in ('f257', 'f258', 'f263', 'f284'):
            if origin in setup:
                assert setup[origin] == meta[origin]
        meta[f'f{i}'] = digest(p/'verified.json')
        if i == 258:
            assert digest(p/'terminal.pt') == r['training']['weights']
            assert digest(p/'rows.json') == r['rows']
        elif i == 263:
            assert digest(p/'Mean.pt') == r['updates']['Mean']['weights']
            assert digest(p/'Mean.npz') == r['updates']['Mean']['raw']
        elif i in (284, 289):
            for k in (('Next', 'Synopsis') if i == 284 else ('Both',)):
                assert digest(p/(k+'.pt')) == r['training'][k]['weights']
                assert digest(p/(k+'-val.npz')) == r['raw'][k+'-val']
        else:
            for key in ('examples', 'Mean', 'Synopsis', 'results-Full', 'results-Tail'):
                assert digest(p/(key+'.npz')) == r['raw'][key]
            assert r['qualified']
    pieces = [bytes.fromhex(z) for z in load(f257/'pieces.json')]
    with np.load(f293/'examples.npz') as a:
        text, context, labels, cues = (a[x] for x in ('text', 'context', 'labels', 'cues'))
    expected = stream(f257, 'report')[np.arange(2048)[:, None]*960+np.arange(576)]
    np.testing.assert_array_equal(text, expected)
    assert context.shape == (512, 2, 544) and labels.shape == (512, 2, 2)
    assert fingerprint(context) == setup['contexts'] and fingerprint(labels) == setup['labels']
    assert np.bincount(cues//64, minlength=8).tolist() == [0, 1, 4, 30, 107, 230, 36, 104]
    def surface(ids):
        return [pieces[z].strip().decode() for z in ids]
    rows = load(f258/'rows.json')
    assert [r['group'] for r in rows] == ['medium']*128+['far']*128+['transfer']*256
    for i, (r, cue, histories, y) in enumerate(zip(rows, cues, context, labels, strict=True)):
        assert np.flatnonzero(histories[0] != histories[1]).tolist() == [cue]
        assert 543-cue == r['token_gap'] and 58 <= r['token_gap'] <= 433
        assert surface(histories[:, cue]) == r['pair'] == surface(y[0]) == surface(y[1])
        assert np.array_equal(y[0], y[1]) and y[0, 0] != y[0, 1]
    lm = base.reader('Dense', f258, None, None).requires_grad_(False)
    meta['frozen'] = frozen_hash(lm)
    assert meta['frozen'] == setup['frozen']
    history = np.concatenate([text[:, :544], context.reshape(-1, 544)])
    return meta, lm, history, text[:, 544:].copy(), labels, cues, pieces


def gpu(x):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.long, device='cuda')


def writer(name, f263, f284, f289):
    if name == 'Mean':
        return base.reader('Mean', None, f263, None).requires_grad_(False), None
    model = Writer(f263).cuda()
    path = (f289 if name == 'Both' else f284)/(name+'.pt')
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    model.eval().requires_grad_(False)
    return model.tree, model.key


def frozen(models):
    return [frozen_hash(m) for m in models if m is not None]


def send(models, fields):
    tree, projection = models
    w = np.concatenate([base.send(tree, fields[i:i+2048], 16)[0] for i in range(0, len(fields), 2048)])
    return (w if projection is None else key_wire(projection, w)), w


def features(models, p, q):
    qwire = send(models, q)[0]
    pwire, root = send(models, p.reshape(-1, 64))
    return qwire, pwire, root


def predict(lm, ids, targets, answers, cross):
    """Only already observed real targets may enter subsequent predictions."""
    t = {}
    if len(ids) == probe.TOTAL:
        y = gpu(targets)
        x = torch.cat([gpu(ids[:probe.TEXT]), y[:, :-1]], dim=1)
        t.update(prefix_adapter.predict(lm, None, None, x, y))
    def names(rows):
        return prefix_adapter.predict(lm, None, None, gpu(rows), gpu(answers.reshape(-1, 1, 2)))
    own = ids[-2*probe.PAIRS:]
    t['names'] = names(own)
    t['cross'] = names(cross) if not np.array_equal(cross, own) else t['names']
    t.update(ids_hash=probe.text_hash(ids), cross_hash=probe.text_hash(cross))
    return t


def baseline(lm, history, targets, labels, f293):
    for name, n in [('Tail', 32), ('Full', 544)]:
        x = history[:, -n:]
        pred = predict(lm, x, targets, labels, x[probe.TEXT:])
        with np.load(f293/f'results-{name}.npz') as a:
            for key in ('cost', 'pred', 'names'):
                np.testing.assert_array_equal(a[key], pred[key])
        if name == 'Tail':
            assert not prefix_probe.hits(pred['names']).any()
            assert not prefix_probe.influence(pred['names']).any()
            loss = pred['cost'].mean()
        else:
            assert pred['cost'].mean() < loss and prefix_probe.hits(pred['names']).sum() >= 256
    # Score the same current label under destructive changes to later inputs.
    x = np.concatenate((history[:32], targets[:32, :-1]), axis=1)
    a = prefix_adapter.predict(lm, None, None, gpu(x), gpu(targets[:32]))
    x[:, 544:] = (x[:, 544:]+1) % 10000
    b = prefix_adapter.predict(lm, None, None, gpu(x), gpu(targets[:32]))
    for key in ('pred', 'cost'):
        np.testing.assert_array_equal(a[key][:, 0], b[key][:, 0])
    assert np.any(a['cost'][:, 1:] != b['cost'][:, 1:])


def preflight(meta, lm, history, targets, labels, pieces, f257, f263, f284, f289, f293):
    import test_subword_retrieve as test
    test.ranking()
    test.balance()
    test.crossover()
    test.budget()
    baseline(lm, history, targets, labels, f293)
    scope = np.concatenate([history[:32], targets[:32]], axis=1)
    p, q = probe.parts(scope[:, :544])
    scope[:, 512:528] = 0
    scope[:, 544:] = 0
    for u, v in zip(probe.parts(scope[:, :544]), (p, q), strict=True):
        np.testing.assert_array_equal(u, v)
    change = p.copy()
    change[:, 2] = np.roll(change[:, 2], 1, axis=0)
    a, b = [probe.trigram(z, q, pieces) for z in (p, change)]
    assert np.flatnonzero((a != b).any(0)).tolist() == [2]
    val = base.panel(f257, 'validation')
    for k in probe.KEYS:
        model = writer(k, f263, f284, f289)
        before = frozen(model)
        if k == 'Mean':
            with np.load(f263/'Mean.npz') as a:
                np.testing.assert_array_equal(send(model, base.panel(f257, 'report'))[0], a['wire3'])
        else:
            v = base.extract('Mean', model[0], val.reshape(-1, 16), val)
            with np.load((f289 if k == 'Both' else f284)/f'{k}-val.npz') as a:
                for key in ('q', 'p'):
                    wire = v[key+'wire']
                    np.testing.assert_array_equal(wire, a[key+'root'])
                    np.testing.assert_array_equal(key_wire(model[1], wire), a[key+'wire'])
                    np.testing.assert_array_equal(v[key+'p'], a[key+'p'])
        x, y, z = features(model, p, q)
        u, v, w = features(model, change, q)
        np.testing.assert_array_equal(x, u)
        for src, dst in [(y, v), (z, w)]:
            assert np.all((src != dst).any(-1).reshape(32, 8) == (np.arange(8) == 2))
        assert frozen(model) == before
    assert frozen_hash(lm) == meta['frozen']
    counts = dict(archives=6, cases=2560, wires=4, causal=5, baseline=2, balanced=3,
                  ranks=3, crossover=3, budget=5)
    meta['observations'] = observations(SPEC, {k:(0, v) for k, v in counts.items()})


def rank_archive(history, pieces, f257, f263, f284, f289, f293, save):
    """No labels, targets or cues. Use one model at a time to bound memory."""
    p, q = probe.parts(history)
    val = base.panel(f257, 'validation')
    scores = dict(Trigram=probe.trigram(p, q, pieces))
    for k in probe.KEYS:
        model = writer(k, f263, f284, f289)
        before = frozen(model)
        qwire, pwire, root = features(model, p, q)
        z = dict(qwire=qwire, pwire=pwire, qval=send(model, val.reshape(-1, 16))[0],
                 pval=send(model, val)[0])
        scores[k] = probe.similarity(**z)
        if k == 'Both':
            z['root'] = roots = root
        if k in ('Mean', 'Synopsis'):
            with np.load(f293/f'{k}.npz') as a:
                np.testing.assert_array_equal(pwire[:8*probe.TEXT], a['text'])
                np.testing.assert_array_equal(pwire[8*probe.TEXT:], a['names'])
        assert frozen(model) == before
        save('key-'+k, z)
        del model, z
    ranks = probe.rank(scores)
    save('similarities', scores)
    save('orders', ranks)
    return p, ranks, roots


def reopen(roots, ranks, f263, f284, f289):
    """Direct root decode after rankings are committed, including the all-open reference."""
    model = writer('Both', f263, f284, f289)
    before = frozen(model)
    def decode(w):
        return base.receive(model[0], w, 16, 3)[1]
    ids = np.concatenate([decode(z) for z in np.split(roots, 12)]).reshape(-1, 8, 64)
    # Verify the actual selected-root route independently of the full-open cache.
    rows = np.arange(0, len(ids), 12)
    idx = np.sort(ranks['Both'][0, rows, :2], axis=1)
    chosen = roots.reshape(-1, 8, 1024)[rows[:, None], idx]
    fresh = decode(chosen.reshape(-1, 1024))
    np.testing.assert_array_equal(fresh.reshape(-1, 2, 64), ids[rows[:, None], idx])
    assert before == frozen(model)
    return ids


def evaluate(lm, selected, body, tail, targets, labels):
    batch = []
    for addr in selected:
        n = len(addr)
        x = probe.assemble(body[-n:], tail[-n:], addr)
        alt = probe.crossed(addr[-2*probe.PAIRS:])
        y = probe.assemble(body[probe.TEXT:], tail[probe.TEXT:], alt)
        batch.append(predict(lm, x, targets, labels, y))
    return {k:np.stack([row[k] for row in batch]) for k in batch[0]}


@torch.no_grad()
def main(mode, out, f257, f258, f263, f284, f289, f293):
    assert mode in ('preflight', 'run', 'verify')
    torch.set_float32_matmul_precision('highest')
    meta, lm, history, targets, labels, cues, pieces = inputs(f257, f258, f263, f284, f289, f293)
    if mode == 'preflight':
        out.mkdir(parents=True, exist_ok=True)
        preflight(meta, lm, history, targets, labels, pieces, f257, f263, f284, f289, f293)
        return write(out/'setup.json', meta)
    old = load(out/'setup.json')
    assert old.pop('observations') and old == meta
    verify = mode == 'verify'
    raw, stats, outcomes = {}, {}, {}
    def save(key, data):
        raw[key] = base.store(out, key, data, verify)
    original, ranks, roots = rank_archive(history, pieces, f257, f263, f284, f289, f293, save)
    read = reopen(roots, ranks, f263, f284, f289)
    save('live', dict(ids=read))
    quality, copied = probe.opening(original, read, cues)
    tail = history[:, -32:].copy()
    bank = {'Exact':original, 'Read':read}
    with np.load(f293/'results-Full.npz') as a:
        full = prefix_probe.hits(a['names'])
    for name, selected, detail in probe.scenarios(ranks, cues):
        y = evaluate(lm, selected, bank[detail], tail, targets, labels)
        if name in ('Tail', 'Full'):
            with np.load(f293/f'results-{name}.npz') as a:
                for key in ('cost', 'pred', 'names'):
                    np.testing.assert_array_equal(y[key][0], a[key])
        save('results-'+name, y)
        exact = copied if detail == 'Read' else np.ones_like(copied)
        z, outcomes[name] = probe.record(y, selected, targets, cues, exact, full)
        stats[name] = z
        print(name, z.get('bits'), z['paired'], z['retained'], z['copied_retained'], z['cue_both'])
    assert meta['frozen'] == frozen_hash(lm)
    paired = probe.contrasts(outcomes)
    budgets = {str(k):probe.rate(k) for k in (0, 1, 2, 4, 8)}
    result = dict(setup=digest(out/'setup.json'), raw=raw, stats=stats, paired=paired,
                  opening=quality, budgets=budgets, **probe.verdicts(stats, paired))
    if verify:
        assert result == load(out/'scores.json')
        write(out/'verified.json', result)
    else:
        write(out/'scores.json', result)
    print(result['decision'], result['verdicts'])


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 9
    main(sys.argv[1], *map(Path, sys.argv[2:]))
