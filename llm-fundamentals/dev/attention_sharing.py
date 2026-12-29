"""F179. Share only the addresses in a causal replay. No model imports."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import time

import numpy as np

import attention_benchmark as b
import attention_replay as replay
import search_scalar

SPEC = b.HERE.parent/'tasks/00167-attention-sharing.json'
SPANS = (4096, 5376, 6656, 8064)
POS = np.concatenate([np.arange(n,n+128) for n in SPANS])
TILES = (8,32,128)
NAMES = ('Tree','Recent','Lag','PrevRoute','Share8','Share32','Share128',
         'Time8','TimeRecent','TimeShare8','TimeShare32','TimeShare128')


class Shared:
    """Selector plug-in with causal tile state. Instantiate once per head."""
    def __init__(self, tile, parts=1):
        if tile <= 0 or 128 % tile:
            raise ValueError('tile must divide the block size')
        self.tile, self.parts = tile, parts
        self.anchor = None
        self.calls = 0

    def __call__(self, query, memory, beam):
        t = memory.length-1
        if t % self.tile == 0:
            self.anchor = t
            self.cells = replay.descent(query, memory, beam, parts=self.parts)
            self.calls += 1
        if self.anchor is None or not self.anchor <= t < self.anchor+self.tile:
            raise ValueError('replay must include the first query of every tile')
        return self.cells


def selectors(z, pos):
    # Copy only permitted preceding queries, consumed once in chronological order.
    earlier = iter(np.array(z[np.asarray(pos)-1, 0], dtype=np.float64))
    def previous(q, mem, beam):
        return replay.descent(next(earlier), mem, beam)
    def recent(q, mem, beam):
        return replay.descent(q, mem, beam, recent=True, parts=8)
    result = dict(Tree='Tree', Recent='Recent', Lag='Lag', PrevRoute=previous)
    result.update({f'Share{tile}':Shared(tile) for tile in TILES})
    result.update(Time8='Time8', TimeRecent=recent)
    result.update({f'TimeShare{tile}':Shared(tile,8) for tile in TILES})
    assert tuple(result) == NAMES
    return result


def bind(old):
    assert 'torch' not in sys.modules
    manifest = b.load(old/'pack/manifest.json')
    setup = b.load(old/'setup.json')
    assert b.digest(old/'pack/manifest.json') == setup['capture']
    assert b.digest(old/'setup.json') == b.load(old/'verified.json')['setup']
    assert b.digest(SPEC.with_suffix('.md')) == b.load(SPEC)['plan_sha256']
    for name, sha in setup['code'].items():
        assert b.digest(b.HERE/(name+'.py')) == sha
    for case, c in manifest['cases'].items():
        for kind, rec in c['files'].items():
            assert b.digest(old/'pack'/f'{case}-{kind}.npy') == rec['sha256']
    return dict(spec_sha256=b.digest(SPEC), prior=b.digest(old/'verified.json'),
                numpy=np.__version__, code={n:b.digest(b.HERE/(n+'.py')) for n in
                ('attention_sharing','search_scalar','attention_replay','attention_benchmark')})


def native(folder, case):
    target = np.load(folder/f'{case}-outputs.npy', mmap_mode='r')
    worst = 0.
    for l in range(4):
        for h in range(4):
            z, _ = replay.load_head(folder, case, l+1, h+1)
            x = z.astype(float)
            for pos in POS.reshape(-1, 128):
                logits = x[pos,0] @ x[:,1].T / 8
                logits[np.arange(len(z)) > pos[:,None]] = -np.inf
                p = np.exp(logits-logits.max(1,keepdims=True))
                p /= p.sum(1,keepdims=True)
                worst = max(worst,float(abs(p @ x[:,2]-target[l,h,pos]).max()))
    return worst


def control(z):
    pos = POS[:128]
    policies = selectors(z, pos)
    clips = list(replay.rows(z, pos, policies))
    anchor, stale = 0., 0.
    for t, row, _ in clips:
        if t % 32 == 0:
            winner, _ = search_scalar.reference(z[t,0], z[:,1], (t//128-1)*128, 'Mean')
            assert set(winner) == set(row['Tree']['exact']//32)
        for name, obj in policies.items():
            if isinstance(obj, Shared):
                if t % obj.tile == 0:
                    ref = 'Tree' if obj.parts == 1 else 'Time8'
                    anchor = max(anchor, float(abs(row[ref]['output']-row[name]['output']).max()))
                elif row[name]['probes'] != 0:
                    raise AssertionError('unexpected extra search')
        assert np.array_equal(row['Lag']['exact'], row['PrevRoute']['exact'])
        stale = max(stale, float(abs(row['Lag']['output']-row['PrevRoute']['output']).max()))
    for obj in policies.values():
        if isinstance(obj, Shared):
            assert obj.calls == 128//obj.tile
    limit = 39
    shortened = pos[:limit]
    altered = z.copy()
    altered[shortened[-1]+1:] = np.nan
    changed = replay.rows(altered, shortened, selectors(altered, shortened))
    future = max(float(abs(row[m]['output']-clips[i][1][m]['output']).max())
                 for i, (_, row, _) in enumerate(changed) for m in policies)
    return anchor, stale, future


def preflight(folder):
    vals = []
    for case in b.CASES:
        x = native(folder, case)
        z, _ = replay.load_head(folder, case, 4, 2)
        row = (x,*control(z))
        vals.append(row)
        print(case, 'native, anchor, stale, future', row, flush=True)
    x = np.asarray(vals)
    obs = [(0,4), (0,24), (x[:,2].min(),4), (x[:,1].max(),24),
           (x[:,0].max(),len(POS)*64), (0,16), (x[:,3].max(),24)]
    spec = b.load(SPEC)
    assert obs[2][0] > .001 and obs[3][0] < 1e-10 and obs[4][0] < 1e-4 and obs[6][0] < 1e-10
    return [dict(metric=g['metric'],group=g['group'],value=float(v),count=n)
            for g,(v,n) in zip(spec['input']+spec['control']+spec['measurement'],obs,strict=True)]


def job(args):
    folder, case, l, h, verify = args
    z, _ = replay.load_head(folder,case,l+1,h+1)
    positions = POS[-128:] if verify else POS
    methods = selectors(z, positions)
    scores = []
    for t, row, _ in replay.rows(z, positions, methods):
        assert row['Lag']['probes'] == row['PrevRoute']['probes']
        assert np.array_equal(row['Lag']['exact'], row['PrevRoute']['exact'])
        assert all(r['exact_reads'] == 128 for r in row.values())
        for name, obj in methods.items():
            if isinstance(obj, Shared):
                ref = row['Tree' if obj.parts == 1 else 'Time8']
                same = t % obj.tile == 0
                assert ref['summaries'] == row[name]['summaries']
                assert row[name]['probes'] == (ref['probes'] if same else 0)
                assert not same or abs(row[name]['error2']-ref['error2']) < 1e-12
        scores.append([[row[m][k] for k in b.COLS[:-1]] for m in NAMES])
    for obj in methods.values():
        if isinstance(obj, Shared):
            assert obj.calls == len(positions)//obj.tile
    return np.asarray(scores)


def summary(x):
    rows = x.reshape(-1,len(NAMES),len(b.COLS)-1)
    data = {}
    for m, avg in zip(NAMES, rows.mean(0), strict=True):
        r = dict(zip(b.COLS[:-1], avg.tolist()))
        r['rrmse'] = (r['error2']/r['norm2'])**.5
        data[m] = r
    return data


def passes(data, label, tile):
    arm = data[f'{label}Share{tile}']
    fresh = data['Time8' if label else 'Tree']
    recent = data[label+'Recent']
    return (fresh['rrmse'] < recent['rrmse'] and
            arm['rrmse'] <= min(fresh['rrmse']+.01, .5*(fresh['rrmse']+recent['rrmse'])) and
            arm['tv'] <= fresh['tv']+.01 and
            arm['probes']*8 <= fresh['probes']+1e-12)


def decisions(results):
    result = {}
    for group in ('', 'Time'):
        ok = {case:[t for t in TILES if passes(rec['overall'],group,t)]
              for case,rec in results.items() if case.startswith('report-')}
        common = sorted(set.intersection(*(set(v) for v in ok.values())))
        result[group or 'Tree'] = dict(passing=ok, largest=max(common,default=None))
    return result


def main(mode, out, old, workers):
    start = time.monotonic()
    info = bind(old)
    path = out/'setup.json'
    out.mkdir(exist_ok=True, parents=True)
    if mode == 'preflight':
        b.write(path, dict(info,observations=preflight(old/'pack')))
        return
    assert mode in ('run','verify') and all(b.load(path)[k]==v for k,v in info.items())
    result = {}
    verify = mode == 'verify'
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for case in b.CASES:
            args = [(old/'pack',case,l,h,verify) for l in range(4) for h in range(4)]
            x = np.stack(list(pool.map(job, args))).reshape(4,4,-1,len(NAMES),len(b.COLS)-1)
            file = out/f'{case}.npy'
            if verify:
                saved = np.load(file, allow_pickle=False)
                np.testing.assert_array_equal(saved[:,:, -128:], x)
                x = saved
            else:
                np.save(file, x)
            assert x.shape[:3] == (4,4,512) and np.isfinite(x).all()
            result[case] = dict(sha=b.digest(file), overall=summary(x), layers=[summary(y) for y in x],
                                spans=[summary(x[:,:,i:i+128]) for i in range(0,len(POS),128)])
            print(case, {m:round(r['rrmse'],5) for m,r in result[case]['overall'].items()}, flush=True)
            assert time.monotonic()-start < 1200
    assert 'torch' not in sys.modules
    obj = dict(cases=result, setup=b.digest(path), methods=NAMES, fields=b.COLS[:-1],
               positions=POS.tolist(), decisions=decisions(result))
    if verify:
        assert json.loads(json.dumps(obj)) == b.load(out/'scores.json')
    b.write(out/('verified.json' if verify else 'scores.json'), obj)
    print(mode,obj['decisions'],round(time.monotonic()-start,2),'seconds')


if __name__ == '__main__':
    main(sys.argv[1], *map(Path,sys.argv[2:4]), int(sys.argv[4]))
