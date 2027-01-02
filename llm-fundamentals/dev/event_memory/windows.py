"""F675. Hold the F674 record fixed and vary overlap below and above it."""
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from . import boundaries, features, panel, pointer, record
from .common import configure, dump, gate, sha

STEPS = (8, 4, 2, 1)
ARMS = tuple(map(str, STEPS)) + ('period', 'period15', 'gated15')


def inputs(prior, base):
    record.locked(prior)
    assert sha(prior/'confirm64.npz') == '1b5a75a998bbe205dad5394dc175ebe14327804c304861536d7e4d92ce1b6d93'
    assert sha(prior/'boundaries.npz') == 'af7999ce2f4babb7a1c41a1e71b13a5696a9870f681da6696d43cb8ea697cb8a'
    tok = base/'exp_00257/001_corpus'
    with np.load(prior/'confirm64.npz') as f:
        keep = f['pos'] == 3
        x, y, t = (f[key][keep] for key in ('x','y','template'))
    assert x.shape == (10240, 64) and (np.bincount(t) == 1280).all()
    truth = 24 + np.array([(1,4,6),(6,4,1)]*3 + [(1,5,3),(6,4,0)])[t]
    gold = pointer.literal(y, pointer.dictionaries(tok, panel.NAMES))
    words = panel.vocab(tok)
    for shift in range(8):
        z = np.roll(x, -shift, axis=1)
        assert np.array_equal(np.take_along_axis(z, truth-shift, 1), gold)
        assert np.array_equal(panel.parse(z[:, 24-shift:32-shift], tok), y)
    return x, t, truth, gold, words


def windows(x):
    return np.lib.stride_tricks.sliding_window_view(x, 8, axis=1)


def schedules(x, dot):
    ends = x[:, 7:] == dot
    # In this controlled panel all rows in a shift share punctuation.
    assert np.array_equal(ends, np.broadcast_to(ends[:1], ends.shape))
    period = np.flatnonzero(ends[0])
    starts = dict.fromkeys([*period, 0, 56, *range(0,57,4)])
    filled = np.array(sorted(list(starts)[:15]))
    assert len(filled) == 15 and np.isin(period, filled).all()
    for step in STEPS:
        yield str(step), np.arange(0, 57, step), None
    yield 'period', period, None
    yield 'period15', filled, None
    yield 'gated15', filled, ends[:,filled]


def check(prior, base, e5, out, spec):
    out.mkdir(exist_ok=False, parents=True)
    config = configure(675)
    x, t, truth, gold, words = inputs(prior, base)
    obs = [('source','locked',5,1)]
    obs += [('labels', str(i), len(x), 1) for i in range(8)]
    for k in range(1,58):
        # A unique maximum in every possible position, then a complete tie.
        v = np.r_[np.eye(k), np.ones((1,k))]
        wire = pointer.pack(np.zeros((k+1,k,3)), np.repeat(v[...,None],3,axis=2))
        for step in (4,2):
            assert np.array_equal(record.maximum(wire,step)[1],v.argmax(1))
    obs.append(('edge','all',57,1))
    for shift in range(8):
        source = truth-shift
        assert (source >= 24-shift).all() and (source < 32-shift).all()
        assert 24-shift in np.arange(57)
    obs.append(('coverage','all',len(x)*8,1))
    tiny = [np.roll(x[:256],-i,axis=1) for i in range(8)]
    ids = features.distinct([windows(z).reshape(-1,8) for z in tiny])
    wire, at, sig = record.encode(prior, base, e5, ids)
    with np.load(prior/'boundaries.npz') as ref:
        for i,z in enumerate(tiny):
            ix = boundaries.positions(z, ids).reshape(len(z),8)
            a = at[ix] + 8*np.arange(8)[None,:,None]
            for step in (2,4):
                chosen = record.maximum(wire[ix],step)[1]
                assert np.array_equal(a[np.arange(len(z)),chosen], ref[f'cut{i}_at'][:len(z)])
            obs.append(('replay',str(i),len(z),1))
    fixture = np.zeros((256,15,3,4), dtype='u1')
    fixture[:,14] = pointer.pack(gold[:256], np.ones((256,3)))
    for step in (4,2):
        actual = pointer.unpack(record.maximum(fixture,step)[0])[0]
        assert np.array_equal(actual,gold[:256])
        assert not (actual[:,::-1] == gold[:256]).all(1).any()
    obs.extend([('transmit','true',256,1),('transmit','reversed',256,0)])
    dump(out/'config.json',dict(config=config, preflight=sig))
    gate(out,spec,obs)


def panel_windows(x):
    # All rotations are contiguous slices of these cyclic starts. The wrap
    # here reproduces F674's rotated text, never a window beyond its end.
    return windows(np.concatenate((x, x[:,:7]), axis=1))


def measure(k, selected, z, at, wire, truth, gold, t, starts, allowed, fixed):
    row = np.arange(len(z))
    candidates = starts if allowed is None else starts[allowed[0]]
    assert np.isin(selected,candidates).all()
    source = (at[row,selected] == truth).all(1)
    answer = (pointer.unpack(wire[row,selected])[0] == gold).all(1)
    assert (source <= answer).all()
    if fixed is None:
        assert k == '8'
        fixed = source
    copies = (at[:,candidates] == truth[:,None]).all(2).sum(1)
    cover = ((candidates <= truth.min(1)[:,None]) &
             (candidates + 8 > truth.max(1)[:,None])).any(1)
    assert ((copies > 0) <= cover).all()
    stats = dict(source=int(source.sum()),answer=int(answer.sum()),
                 gained=int((source & ~fixed).sum()), lost=int((~source & fixed).sum()),
                 oracle=int((copies>0).sum()), copies=int((copies>1).sum()),
                 covered=int(cover.sum()), by_template=np.bincount(t[source],minlength=8).tolist(),
                 groups=int(source.reshape(-1,4).all(1).sum()))
    return source, stats


def evaluate(prior, base, e5, out, audit):
    configure(675)
    x,t,truth,gold,words = inputs(prior,base)
    vocab = {v:k for k,v in words.items()}
    tic = perf_counter()
    cyclic = panel_windows(x)
    ids = features.distinct([cyclic.reshape(-1,8)])
    ix = boundaries.positions(cyclic.reshape(-1,8),ids).reshape(len(x),64)
    messages, relative, signatures = record.encode(prior,base,e5,ids)
    elapsed = perf_counter()-tic
    print(len(ids), 'unique windows with both frozen models in', elapsed)
    rng = np.random.default_rng(675)
    cases = [int(rng.choice(np.flatnonzero(t==v))) for v in range(8)]
    examples = []
    results = {a:dict(shifts={}) for a in ARMS}
    with np.load(prior/'boundaries.npz') as old:
        for i in range(8):
            z = np.roll(x,-i,axis=1)
            lookup = ix[:,i:i+57]
            assert np.array_equal(ids[lookup],windows(z))
            wire = messages[lookup]
            at = (relative[lookup] + np.arange(57)[None,:,None]).astype('u1')
            winners = []
            fixed = None
            for name,starts,allowed in schedules(z,words['.']):
                leaves = wire[:,starts]
                plain,ix4,d4 = record.maximum(leaves,4,allowed)
                shared,ix2,d2 = record.maximum(leaves,2,allowed)
                assert np.array_equal(plain,shared) and np.array_equal(ix4,ix2)
                selected = starts[ix2]
                src,counts = measure(name, selected, z,at,wire,truth-i,gold,t,starts,allowed,fixed)
                counts.update(disjoint=d4, overlap=d2)
                results[name]['shifts'][str(i)] = counts
                if name == '8':
                    fixed = src
                    assert np.array_equal(at[np.arange(len(z)),selected],old[f'cut{i}_at'])
                winners.append(selected)
            assert np.array_equal(winners[4],winners[6])
            print('shift',i,{a:results[a]['shifts'][str(i)]['source'] for a in ARMS})
            data = dict(wire=wire,at=at,winner=np.stack(winners,1).astype('u1'))
            path = out/f'shift{i}.npz'
            if audit:
                with np.load(path) as file:
                    assert all(np.array_equal(file[key],val) for key,val in data.items())
            else:
                np.savez(path,**data)
            for j in cases:
                examples.append(dict(template=int(t[j]),shift=i,words=[vocab[w] for w in z[j]],
                                     truth=(truth[j]-i).tolist(), at=at[j].tolist(),
                                     scores=record.strength(wire[j]).tolist()))
    scores = dict(arms=results, size=len(ids), features=signatures)
    samples = dict(examples=examples, counts={a:[s['source'] for s in results[a]['shifts'].values()]
                                              for a in ARMS[:4]})
    if audit:
        for fn, data in [('results',scores),('examples',samples)]:
            assert data == json.loads((out/(fn+'.json')).read_text())
        from .window_audit import audit as recount
        recount(prior,out)
    else:
        dump(out/'results.json',scores)
        dump(out/'examples.json',samples)
        dump(out/'timing.json',dict(encode_seconds=elapsed, total_seconds=perf_counter()-tic))


def run(cmd, prior, base, e5, out, spec):
    if cmd == 'check':
        return check(prior,base,e5,out,spec)
    assert sha(spec) == json.loads((out/'qualification.json').read_text())['spec_sha256']
    assert cmd in ('fit','audit')
    evaluate(prior,base,e5,out,cmd=='audit')


if __name__ == '__main__':
    run(sys.argv[1], *map(Path,sys.argv[2:]))
