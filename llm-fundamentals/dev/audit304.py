"""F304. CPU recount from actual compact records, selected addresses and saved reads."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

import audit283
import audit290
from audit257 import digest, load
from audit276 import standardized
from audit280 import unpack_reference
from audit286 import close, spread

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00292-subword-compact.json'
MAPS = ('Raw', 'Next', 'Synopsis', 'Shift')
SPLITS = ('hard', 'random')
equal = np.testing.assert_array_equal


def packet(raw):
    assert raw.ndim == 2 and raw.shape[1] == 96 and raw.dtype == np.uint8
    x = unpack_reference(raw, 'Hybrid')
    return x.astype('<f2').reshape(len(x), 512).view('u1')


def provenance(out, paths):
    cfg, r = load(out/'setup.json'), load(out/'verified.json')
    spec = load(SPEC)
    assert digest(SPEC) == cfg['spec_sha256'] and digest(SPEC.with_suffix('.md')) == spec['plan_sha256']
    for g, a in zip(spec['input']+spec['control']+spec['measurement'], cfg['observations'], strict=True):
        assert g['group'] == a['group'] and g['metric'] == a['metric'] == 'errors'
        assert g['min_count'] <= a['count'] and g['op'] == '==' and g['limit'] == a['value'] == 0
    assert r == load(out/'scores.json') and r['setup'] == digest(out/'setup.json')
    for k, h in cfg['code'].items():
        assert digest(HERE/(k+'.py')) == h
    for n, src in zip((257, 278, 280, 281, 283, 290), paths, strict=True):
        info = load(src/'verified.json')
        assert info == load(src/'scores.json') and digest(src/'verified.json') == cfg[f'f{n}']
        assert digest(src/'setup.json') == info['setup']
        if n == 257:
            assert digest(src/'pieces.json') == load(src/'setup.json')['artifacts']['pieces.json']
            for key in ('validation', 'report'):
                assert digest(src/(key+'.bin')) == info['splits'][key]['sha']
        if n == 278:
            for tag in ('inputs.npz', 'labels.npz'):
                assert digest(src/tag) == info['raw'][tag]
        if n == 280:
            assert digest(src/'Hybrid.pt') == info['updates']['Hybrid']['weights']
            assert digest(src/'Hybrid.npz') == info['updates']['Hybrid']['raw']
            with np.load(src/'Hybrid.npz') as a, np.load(out/'report.npz') as trial:
                agreement = cfg['agreement']
                equal(trial['wire'].shape, [2048, 96])
                close(agreement['id'], (a['pred'] == trial['pred']).mean())
                close(agreement['bit'], (np.unpackbits(a['wire']) == np.unpackbits(trial['wire'])).mean())
                assert min(agreement.values()) >= (1. if '4090' in cfg['device'] else .99)
        if n == 281:
            assert digest(src/'pairs.npz') == info['raw']
        if n == 283:
            for k in MAPS:
                for s in ('val', *SPLITS):
                    assert digest(src/f'{k}-{s}.npz') == info['raw'][k+'-'+s]
            assert cfg['initial'] == load(src/'setup.json')['initial']
            assert cfg['order'] == load(src/'setup.json')['order']
        if n == 290:
            assert digest(src/'panel.npz') == info['raw']['panel']
    for k, v in r['raw'].items():
        assert digest(out/(k+'.npz')) == v
    assert cfg['parameters'] == 2*(512*512+512)
    assert digest(out/'updates.npz') == r['training']['raw'] and r['training']['steps'] == 8192
    for j in audit283.TIMES:
        assert digest(out/f'maps-{j}.pt') == r['training']['weights'][str(j)]
    assert cfg['validation'] == r['fidelity']['val']
    with np.load(out/'Raw-held.npz') as held:
        for k in ('Passage', 'Next', 'Synopsis'):
            with np.load(out/f'train-{k}.npz') as a:
                x = a['wire']
                assert x.shape == (1040, 256, 96) and x.dtype == np.uint8
                equal(held[k], packet(x[:16].reshape(-1, 96)))
                assert sha256(x[16:]).hexdigest() == r['cache'][k]
    audit283.history(out, r, cfg)
    return r


def fidelity(read, ids, report, pos=None):
    words = ids.reshape(read.shape)
    assert read.shape[1] in (16, 64) and read.max() < 10000 and read.dtype == np.uint16
    same = read == words
    close(report['token'], same.mean())
    close(report['positions'], same.mean(0))
    close(report['exact'], (same.sum(1) == same.shape[1]).mean())
    close(report['leaf'], (same.reshape(-1, 8).sum(1) == 8).mean())
    close(report['donor'], (words == np.vstack(np.split(read, 2)[::-1])).mean())
    if pos is not None:
        marker = same[np.arange(len(pos)), pos]
        close(report['marker'], marker.mean())
        close(report['other'], same[np.arange(16) != pos[:, None]].mean())
        return marker


@lru_cache(maxsize=4)
def draws(n):
    rng = np.random.default_rng(2751)
    return np.array([np.bincount(row, minlength=n) for row in rng.integers(n, size=(5000, n))], dtype='f8')


def interval(row, x, counts=None):
    n = len(x)
    if counts is None:
        counts = np.ones(n)
    active = counts > 0
    w = counts[active]
    a = draws(len(w))
    close(row['estimate'], np.average(x, weights=counts))
    if 'episodes' in row:
        close(row['episodes'], x)
    dist = (a @ (x[active]*w))/(a @ w)
    close(row['ci95'], np.percentile(dist, [2.5, 97.5]))


def sliced(y, mask, report):
    n = mask.sum((1, 2))
    scores = (y*mask).sum((1, 2))/np.maximum(1, n)
    interval(report, scores, n)
    close([report['forward'], report['backward']], [y[:, i][mask[:, i]].mean() for i in (0, 1)])
    return scores, n


def contests(s, labels, records):
    """Recompute both candidate orders, all masks and votes from the physical labels."""
    t, r, exact = labels
    answer = np.stack([t, t.argsort(1)], axis=1)
    values = np.stack([s, s.swapaxes(1, 2)], axis=1)
    all_rows = np.ones_like(answer, dtype=bool)
    views = [('four', values, all_rows)]
    if r.min() >= 0:
        other = np.stack([r, r.argsort(1)], axis=1)
        use = (np.arange(4) == answer[..., None]) | (np.arange(4) == other[..., None])
        rivals = np.where(use, values, -np.inf)
        keep = np.stack([exact, np.take_along_axis(exact, t.argsort(1), axis=1)], 1).astype(bool)
        views.extend([('two', rivals, all_rows), ('exact_two', rivals, keep)])
    for kind, matrix, mask in views:
        selected = matrix >= matrix.max(3, keepdims=True)-1e-9
        count = selected.sum(3)
        votes = selected/count[..., None]
        hit = np.take_along_axis(votes, answer[..., None], axis=3)[..., 0]
        rec = records[kind]
        assert rec['ties'] == (count[mask] > 1).sum() and rec['strict'] == (hit[mask] == 1).sum()
        equal(rec['counts'], mask.sum((1, 2)))
        amounts = sliced(hit, mask, rec)
        yield kind, amounts, mask, votes, hit, answer


def delivery(kind, mask, vote, hit, truth, ids, pred, raw, table, joint):
    directions = {}
    fields = {}
    width = 4 if kind == 'four' else 2
    key = 'four' if width == 4 else 'two'
    equal(raw[key+'_votes'], vote)
    for d, (dest, title) in enumerate([('passage', 'forward'), ('query', 'backward')]):
        ix = np.arange(len(mask))[:, None]
        read = pred[d].reshape(ids[d].shape)
        wanted = ids[d][ix, truth[:, d]]
        right = read[ix, truth[:, d]] == wanted
        chars = right.mean(2)
        ok = right.all(2)
        same = read[:, None, :, :] == wanted[:, :, None, :]
        w = vote[:, d]
        equal(raw[key+'_'+dest], read[ix, w.argmax(2)])
        rows = dict(available=ok, uniform=ok/width, joint=hit[:, d]*ok, gain=(hit[:, d]-1/width)*ok,
                    exact=(w*same.all(3)).sum(2), token=(w*same.mean(3)).sum(2))
        for field, x in rows.items():
            fields.setdefault(field, []).append(x)
        if kind == key and joint is not None:
            a = (hit[:, d]*chars).mean(1)
            z = joint[kind][title]
            interval(z['returned'], a)
            close(z['uniform'], chars.mean()/width)
            interval(z['gain'], ((hit[:, d]-1/width)*chars).mean(1))
            directions[title] = a
    for k, x in fields.items():
        sliced(np.stack(x, axis=1), mask, table[k])
    return directions


def uncentered(a, key):
    v = a[key].view('<f2').astype('f8')
    return (v/np.linalg.norm(v, axis=1, keepdims=True)).reshape(-1, 4, 512)


def view(folder, split, name, info, labels, ids, decoded, gain):
    rates, got = {}, {}
    with np.load(folder/f'{name}-{split}.npz') as raw, np.load(folder/f'{name}-val.npz') as val:
        def mat(fn):
            q, p = [fn(k).reshape(-1, 4, 512) for k in ('qwire', 'pwire')]
            return q @ p.swapaxes(1, 2)
        s = mat(lambda key: standardized(raw, val, key))
        close(s, raw['sim'])
        for field, tag in [('qwire', 'query'), ('pwire', 'passage')]:
            spread(raw[field], raw[field].view('<f2').astype('f8'), info['spread'][tag])
        for kind, amounts, mask, votes, hit, truth in contests(s, labels, info['key']):
            rates[kind] = amounts
            z = delivery(kind, mask, votes, hit, truth, ids, decoded, raw, info['detail'][kind], gain)
            if z:
                got[kind] = z
        for tag, matrix in [('plain', mat(lambda key: uncentered(raw, key))),
                            ('rotated', s[:, :, [3, 0, 1, 2]])]:
            close(matrix, raw[tag])
            list(contests(matrix, labels, info[tag]))
    return rates, got


def stories(out, result, f257, f278, f283):
    pieces = [bytes.fromhex(v) for v in load(f257/'pieces.json')]
    anchor = load(f283/'verified.json')
    lexical = load(f278/'verified.json')['lexical']
    with np.load(out/'physical-val.npz') as a, np.load(out/'Raw-val.npz') as raw, np.load(out/'validation-read.npz') as v:
        data = np.fromfile(f257/'validation.bin', dtype='<u2')
        basis = data[np.arange(256)[:, None]*384+np.arange(64)]
        for k, length, name in [('p', 64, 'passage'), ('q', 16, 'query')]:
            equal(packet(a[k]), raw[k+'wire'])
            fidelity(v[k+'p'], basis.reshape(-1, length), result['fidelity']['val'][name])
        fidelity(a['qread'], basis.reshape(-1, 16), result['fidelity']['val']['query_fp16'])
    for s in SPLITS:
        with np.load(f278/'inputs.npz') as a, np.load(f278/'labels.npz') as t:
            p, q = a[s+'_passages'], a[s+'_queries']
            labels = tuple(t[s+'_'+x] for x in ('truth', 'rival', 'exact'))
        with np.load(out/f'physical-{s}.npz') as a, np.load(out/f'Raw-{s}.npz') as raw:
            equal(packet(a['p']), raw['pwire'])
            equal(packet(a['q']), raw['qwire'])
            for side, title in [('p', 'passage'), ('q', 'query')]:
                spread(a[side], raw[side+'wire'].view('<f2').astype('f8'), result['views'][s]['Raw']['spread'][title])
            pred = [raw['pp'], raw['qp']]
            full = a['qread']
        with np.load(out/f'QueryFP16-{s}.npz') as x, np.load(out/f'Synopsis-{s}.npz') as y:
            equal(x['pwire'], y['pwire'])
        for observed, orig, field in zip([*pred, full], [p, q, q], ('passage', 'query', 'query_fp16'), strict=True):
            fidelity(observed, orig, result['fidelity'][s][field])
        estimates = {'Trigram':{k:rates for k, rates, *_ in
                                contests(audit283.trigrams(q, p, pieces), labels, lexical[s]['trigram'])}}
        returns = {}
        with np.load(f283/f'Raw-{s}.npz') as f:
            old = [f['pp'], f['qp']]
        for name in MAPS:
            arm = 'Mean'+name
            baseline = result['mean_joint'][s] if name == 'Synopsis' else None
            estimates[arm], returns[arm] = view(f283, s, name, anchor['views'][s][name], labels, (p, q), old, baseline)
        for name in (*MAPS, 'QueryFP16'):
            read = [pred[0], full] if name == 'QueryFP16' else pred
            estimates[name], returns[name] = view(out, s, name, result['views'][s][name], labels, (p, q),
                                                  read, result['joint'][s][name])
        for k in ('Synopsis', 'Next'):
            refs = result['paired'][s][k]
            assert set(refs) == set(estimates)-{k}
            for ref, table in refs.items():
                for kind, (x, n) in estimates[k].items():
                    y, count = estimates[ref][kind]
                    equal(n, count)
                    interval(table[kind], x-y, n)
        for kind, sides in returns['Synopsis'].items():
            for d, y in sides.items():
                for other in ('Raw', 'MeanSynopsis', 'Shift', 'QueryFP16'):
                    interval(result['joint_paired'][s][kind][d][other], y-returns[other][kind][d])
    assert result['fidelity']['val'] == load(out/'setup.json')['validation']


def transfer(out, f257, f290, rec):
    controls = load(f290/'verified.json')
    previous = load(f290/'setup.json')
    with np.load(f290/'panel.npz') as f:
        panel = dict(f)
    for k, h in previous['panel'].items():
        assert sha256(np.ascontiguousarray(panel[k])).hexdigest() == h
    ids, pos = panel['ids'][0], panel['pos']
    equal(ids[np.arange(336), pos], np.tile(panel['markers'], 42))
    equal(pos//8, (np.arange(336)//8+np.arange(336)//4 % 2) % 2)
    freq = np.array(load(f257/'verified.json')['splits']['train']['frequencies'])
    with np.load(f290/'detail.npz') as f:
        correct = (ids == f['decoded']).all(1)
    refs = ('Mean', 'Trigram', 'Words', 'Aligned', 'Frequency', 'FixedNext', 'FixedSynopsis', 'FixedShift')
    scores = {k:audit290.check_view(f290, k, controls, panel, correct, None, previous['centers'], freq)
              for k in refs}
    with np.load(out/'animal-packets.npz') as a:
        ok = fidelity(a['decoded'], ids, rec['detail'], pos)
        good = (ids == a['decoded']).all(1)
        expanded = packet(a['wire'])
        spread(a['wire'][:336], expanded[:336].view('<f2').astype('f8'), rec['views']['Raw']['spread'])
    for k in MAPS:
        name = 'animal-'+k
        info = rec['views'][k]
        with np.load(out/f'{k}-val.npz') as v, np.load(out/(name+'.npz')) as a:
            mean = v['qwire'].view('<f2').mean(0, dtype='f8')
            equal(mean, a['center'])
            if k == 'Raw':
                equal(expanded, a['wire'])
            s = a['intact'].reshape(336, 4)
        scores[k] = audit290.check_view(out, name, dict(views={name:info}), panel, good, None,
                                        {name:sha256(mean).hexdigest()}, freq)
        best = s >= s.max(1, keepdims=True)-1e-9
        w = best[np.arange(336), np.arange(336)%4]/best.sum(1)
        present = ok[np.arange(336) ^ 4]
        audit290.estimate((w*present).reshape(42, 8).mean(1), info['marker']['joint'])
        audit290.estimate(((w-.25)*present).reshape(42, 8).mean(1), info['marker']['gain'])
        close(info['marker']['uniform'], present.mean()/4)
    for k in ('Next', 'Synopsis'):
        paired = rec['paired'][k]
        assert set(paired) == set(scores)-{k}
        for other, result in paired.items():
            audit290.estimate(scores[k]-scores[other], result)
        arm = rec['views'][k]
        x = arm['full']['intact']
        checks = dict(rate=x['estimate'] >= .40, lower=x['ci95'][0] > .25,
                      directions=min(x['directions']) > .25, orientations=min(x['orientations']) > .25,
                      pool=arm['full']['pool']['p5']['estimate'] > .25,
                      neutral=arm['full']['over_neutral']['ci95'][0] > 0,
                      spread=all(not rec['views'][j]['spread']['collapsed'] for j in (k, 'Raw')),
                      marker=arm['marker']['gain']['ci95'][0] > 0)
        checks.update({ref:paired[ref]['ci95'][0] > 0 for ref in ('Shift', 'Mean', 'Trigram')})
        assert checks == rec['checks'][k]
    assert rec['decision'] == ('success' if all(rec['checks']['Next'].values()) else 'negative')


def verdict(result):
    arm = result['views']['hard']['Synopsis']['key']['two']
    lower = {key:r['two']['ci95'][0] for key, r in result['paired']['hard']['Synopsis'].items()}
    detail = result['fidelity']['hard']['passage']
    score = result['joint']['hard']['Synopsis']['two']['forward']['gain']
    ok = dict(rate=arm['estimate'] >= .55, lower=arm['ci95'][0] > .5,
              directions=arm['forward'] > .5 and arm['backward'] > .5,
              raw=lower['Raw'] > 0, shift=lower['Shift'] > 0, joint=score['ci95'][0] > 0,
              direct=detail['token'] >= .80, donor=detail['token'] >= .30+detail['donor'])
    ok['spread'] = all(not v['collapsed'] for name in ('Raw', 'Synopsis')
                       for v in result['views']['hard'][name]['spread'].values())
    assert result['checks'] == ok and result['decision'] == ('success' if all(ok.values()) else 'negative')
    assert result['retained'] == (lower['MeanSynopsis'] > -.05)
    assert result['lexical_target'] == (arm['estimate'] > .60 and ok['directions'] and
                                         min(lower['MeanRaw'], lower['Trigram']) > 0)


def audit(out, f257, f278, f280, f281, f283, f290):
    info = provenance(out, (f257, f278, f280, f281, f283, f290))
    stories(out, info, f257, f278, f283)
    transfer(out, f257, f290, info['animal'])
    verdict(info)
    print('F304 independent CPU recount passed', info['decision'], info['animal']['decision'])


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 8
    audit(*map(Path, sys.argv[1:]))
