"""F531. Independent CPU replay of timing arithmetic, frozen weights and paired forecasts."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

from audit257 import load, digest
from audit524 import archive, close, feature_rows, predict, replay, softmax
import recsa_stream_io as source

eq = np.testing.assert_array_equal
ARMS = ['Recent', 'First', 'Legacy', 'Soft', 'Two', 'Three', 'Linear', 'Single']
WORK = [127, 255, 1302, 1112, 1112, 1367, 1367, 795]
STOPS = [52,56,60,64]


def schedules(d):
    raw = np.stack([np.where(np.isin(d['selected'],bank),
                              np.argsort(bank)[np.searchsorted(np.sort(bank), d['selected']).clip(max=len(bank)-1)],
                              -1) for bank in d['bank']])
    for b, values in enumerate(raw):
        ok = values >= 0
        eq(d['bank'][b][values[ok]], d['selected'][ok])
    eq((raw >= 0).sum(0), np.ones(len(d['selected'])))
    stop = np.full(len(d['selected']), -1, 'i8')
    for k in reversed(STOPS):
        stop[raw.max(0) < k*384] = k
    eq([int((stop == k).sum()) for k in STOPS], [1587,105,116,112])
    return raw, stop


def replica(p, keys, ix, heads, rule):
    params, mu, sd, weight, bias = heads
    k = keys['key'][p['ids']].astype('f8')
    v = keys['v'][ix].astype('f8')
    cos = (k*v[:, None]).sum(-1)/np.sqrt((k*k).sum(-1)*(v*v).sum(-1)[:, None])
    x = np.clip((feature_rows({**p, 'cosine':cos})-mu)/sd, -8, 8)
    logits = (x.reshape(-1, 42) @ weight.T+bias).reshape(-1, 2)
    linear = .75*softmax(np.column_stack((np.zeros(len(x)), logits)))+[.25, 0., 0.]
    three = predict(params, x)
    ii = np.arange(len(three))
    two = np.zeros_like(three)
    two[:, 0] = three[:, 0]
    two[ii, 1+np.argmax(three[:, 1:], 1)] = 1-three[:, 0]
    soft = confidence(p['observed'], p['reference'], rule)
    eq(p['single_observed'][:, :, :32], p['observed'][:, :, :32])
    eq(p['single_observed'][:, :, -32:], p['observed'][:, :, -32:])
    eq(p['single_reference'][:, 32:], p['reference'][:, 32:])
    direct = confidence(p['single_observed'], p['single_reference'], rule)
    return dict(Legacy=soft, Soft=soft, Two=two, Three=three, Linear=linear, Single=direct)


def confidence(costs, ref, rule):
    ii = np.arange(len(costs))
    total = costs.sum(-1)
    rank = total.argmin(1)
    gain = ref.sum(-1)-costs[ii, rank, 32:].sum(-1)
    margin = np.abs(total[:, 0]-total[:, 1])
    z = (np.column_stack((gain, margin))-rule['mean'])/rule['sd']
    accept = (z*rule['beta'][1:]).sum(-1)+rule['beta'][0] > rule['threshold']
    soft = np.zeros((len(ii), 3))
    soft[ii, 1+rank] = np.where(accept, .75, .0625)
    soft[:, 0] = 1-soft.sum(1)
    return soft


def cases(out, src, data, heads, rule, result, source_id, stop):
    per_bank = []
    for b in (0,1):
        keys = source.arrays(src/f'b{b}-keys.npz')
        ref = source.arrays(src/f'b{b}-references.npz')
        ask = np.searchsorted(data['selected'], data['query'][b])
        records = {}
        for k in STOPS:
            tag = f'b{b}-{k}-'
            p = archive(out,result,tag+'prior')
            scores = archive(out,result,tag+'read')
            old = source.arrays(src/(tag+'Cap.npz'))
            before = source.arrays(src/(tag+'read.npz'))
            ix = np.arange(len(stop)) if k == 64 else np.flatnonzero(stop[ask] == k)
            eq(p['ix'], ix)
            eq(p['ask'], ask[ix])
            eq(p['ids'], old['final'][ix])
            assert p['ids'].min() >= 0 and p['ids'].max() < k*384
            for field in ('observed', 'reference'):
                eq(p[field], old[field][ix])
            w = replica(p, keys, ix, heads, rule)
            eq(w['Soft'][:, 1:].argmax(1), old['rank'][ix])
            eq(w['Soft'][:, 0] == .25, old['accepted'][ix])
            read = scores['read']
            eq(read[:, 0], ref['recent'][ix])
            eq(read[np.arange(len(ix)), old['rank'][ix]+1], before['Cap-full'][ix])
            close(scores['Soft-out'], before['Cap-mix'][ix])
            correct = p['ids'] == source_id[b,ask[ix],None]
            ii,jj = np.where(correct)
            eq(read[ii, jj+1], ref['located'][ix[ii]])
            eq(scores['Recent-out'], read[:, 0])
            eq(scores['First-out'], read[:, 1])
            assert np.isfinite(read).all() and read.min() >= 0
            for name, expected in w.items():
                close(p[name], expected)
                close(scores[name+'-out'], replay(expected, read))
            records[k] = {**p,**scores}
        per_bank.append(records)
    return per_bank


def assemble(per_bank, stop, full):
    packet = {}
    for field in ['ids','observed','reference','single_observed','single_reference',*ARMS[2:],*(name+'-out' for name in ARMS)]:
        banks = []
        for records in per_bank:
            base = records[64]
            target = base[field][np.argsort(base['ask'])].copy()
            if not full:
                for k in STOPS[:-1]:
                    a = records[k]
                    eq(np.sort(a['ask']), np.flatnonzero(stop == k))
                    target[a['ask']] = a[field]
            banks.append(target)
        packet[field] = np.stack(banks)
    return packet


def outcomes(packet, row, source_id, stop, new):
    b = source_id.argmax(0)
    ii = np.arange(len(stop))
    base = packet['Recent-out']
    close(row['recent'], base.mean())
    target = source_id.max(0)
    reaches = packet['ids'][b, ii] == target[:, None]
    assert row['opportunities'] == reaches.any(1).sum()
    gains = {}
    for name, n in zip(ARMS, WORK, strict=True):
        r = row['arms'][name]
        assert r['positions'] == n
        if name != 'Recent':
            rank = np.zeros(len(b), 'i8') if name == 'First' else packet[name][b, ii, 1:].argmax(1)
            assert r['preferred'] == reaches[ii, rank].sum()
        z = base-packet[name+'-out']
        close(r['balanced'], z.mean())
        close(r['new'], z[:,new].mean())
        for k in STOPS:
            close(r['by_wave'][str(k)], z[:,stop == k].mean())
        gains[name] = z.mean(-1)
        for label, bank in [('present', b), ('missing', 1-b)]:
            v = z[bank, ii]
            close(r[label]['saved'], v.mean())
            close(r[label]['first'], v[:, 0].mean())
            assert r[label]['harmed'] == (v.sum(1) < -1.e-12).sum()
    drift = row['drift']
    for field in ('observed','reference'):
        err = np.abs(packet[field]-packet['single_'+field])
        assert np.count_nonzero(err) == drift[field]['changed']
        close([err.mean(),err.max()], [drift[field]['mean'],drift[field]['worst']])
    left, right = packet['Soft'], packet['Single']
    changed = left != right
    assert np.count_nonzero(changed.any(-1)) == drift['any']
    assert np.count_nonzero(changed[...,0]) == drift['accept']
    assert np.count_nonzero((left[...,1] > 0) != (right[...,1] > 0)) == drift['rank']
    effects = dict(Single=(gains['Single']-gains['Soft']).mean(0),
                   Two=(gains['Two']-gains['Soft']).mean(0),
                   Three=(gains['Three']-gains['Two']).mean(0),
                   Linear=(gains['Linear']-gains['Three']).mean(0),
                   extra=-gains['Two'][1-b, ii])
    z = np.column_stack(list(effects.values()))
    rng = np.random.default_rng(5312)
    draws = np.zeros((5000, len(effects)))
    for i in (0,1):
        for k in STOPS:
            part = z[(b == i)&(stop == k)]
            m = len(part)
            for j in range(0, 5000, 125):
                picks = rng.integers(m, size=(125, m))
                count = np.stack([np.bincount(a, minlength=m) for a in picks])
                draws[j:j+125] += count @ part
    limits = np.percentile(draws/len(stop), [2.5, 97.5], axis=0)
    for j, name in enumerate(effects):
        close(row['effects'][name], [z[:,j].mean(), *limits[:,j]])


def elapsed(log, timing, packets):
    rng = np.random.default_rng(5311)
    samples = [rng.choice(1920, 512, replace=False) for _ in (0,1)]
    eq(samples, log['sample'])
    assert min(log['build']) > 0. and log['bytes'][0] == log['bytes'][1]
    totals = np.zeros((8,8))
    stages = np.zeros((8,8,3))
    assert len(log['rounds']) == 8
    for i, record in enumerate(log['rounds']):
        assert record['order'] == ARMS[i:]+ARMS[:i]
        for j,name in enumerate(ARMS):
            for b, measurement in enumerate(record['rows'][name]):
                seconds = measurement['seconds']
                tt = measurement['stages']
                assert 0 <= min(tt) and sum(tt) < seconds
                scores = packets[b][64][name+'-out'][samples[b]]
                assert measurement['forecast'] == hashlib.sha256(scores.tobytes()).hexdigest()
                totals[j,i] += seconds
                stages[j,i] += tt
    for j,name in enumerate(ARMS):
        values = totals[j]
        r = timing[name]
        close([r['low'],r['seconds'],r['high']], np.percentile(values,[0,50,100]))
        close(r['stages'], np.percentile(stages[j],50,axis=0))
        close(r['remaining'], np.percentile(values-stages[j].sum(1),50))
    for j, parent in ((3,2),(4,3),(5,3),(6,3),(7,3)):
        close(timing['ratios'][ARMS[j]],np.percentile(totals[j]/totals[parent],50))


def main(out, root):
    cfg, result = load(out/'setup.json'), load(out/'verified.json')
    assert result == load(out/'scores.json') and digest(out/'setup.json') == result['setup']
    assert result['time_sha'] == digest(out/'timings.json')
    paths, setup, code = source.sources(root)
    assert code == cfg['code']
    data = source.arrays(paths[460]/'endings.npz')
    src, stop = schedules(data)
    params = {k:v.numpy() for k,v in torch.load(paths[524]/'Utility.pt',
              map_location='cpu', weights_only=True).items()}
    with np.load(paths[524]/'training.npz') as a, np.load(paths[527]/'learning.npz') as b:
        heads = params, a['mean'], a['scale'], b['weight'], b['bias']
    packets = cases(out, paths[460], data, heads, setup[460]['rule'], result, src, stop)
    for mark in ('first','full'):
        z = assemble(packets, stop, mark == 'full')
        outcomes(z, result[mark], src, stop, data['new'])
    elapsed(load(out/'timings.json'), result['timing'], packets)
    g, h = (result['first']['effects'][key] for key in ('Two','extra'))
    ratios = result['timing']['ratios']
    verdict = 'success' if g[1] > 0 and h[2] < .005 else 'inconclusive'
    if g[0] < .001 or h[0] >= .005:
        verdict = 'negative'
    assert result['forecast'] == verdict
    assert result['practical'] == ('negative' if ratios['Two'] > 1.1 else verdict)
    assert result['pricing'] == ('success' if ratios['Soft'] <= .9 else 'negative')
    print('Verified both stream schedules, mixtures, timings, bounds and decisions.')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
