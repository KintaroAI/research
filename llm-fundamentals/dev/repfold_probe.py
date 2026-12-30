"""F443. Confirm both changes on all shorter histories, then test the longer ones separately."""
import numpy as np

from repfold_panel import GAPS, N, ELIGIBLE

ARMS = ('Wide','Fold','Regroup')
TESTS = (('Fold','Wide'),('Regroup','Fold'),('Regroup','Wide'))


def align(records, expected):
    index = np.concatenate([r['asked'] for r in records])
    present = np.concatenate([r['source'] for r in records])>=0
    order = np.lexsort((index,~present)).reshape(2,-1)
    np.testing.assert_array_equal(index[order],np.tile(expected,(2,1)))
    assert present[order][0].all() and not present[order][1].any()
    out = {k:np.concatenate([r[k] for r in records])[order] for k in records[0]}
    for name in ARMS:
        assert not out[name+'-reached'][1].any()
        assert not (out[name+'-won'] & ~out[name+'-covered']).any()
        assert not (out[name+'-covered'] & ~out[name+'-reached']).any()
    return out


def reduce_row(group):
    result = {}
    for i,name in enumerate(('present','missing')):
        values = {}
        for k,v in group.items():
            if k in ('source','asked'):
                continue
            values[k] = int(v[i].sum()) if v.dtype==bool else float(v[i].mean())
        values['trials'] = len(group['asked'][i])
        result[name] = values
    return result


def decide(row):
    benefit = row['present']
    guard = [row['missing'],row['vsRecent']]
    coverage = list(row['coverage'].values())
    if benefit[0]<.001 or min(r[0] for r in guard)<=-.001 or min(r[0] for r in coverage)<-.01:
        return 'negative'
    if benefit[1]<=0 or min(r[1] for r in guard)<=-.001 or min(r[1] for r in coverage)<-.01:
        return 'inconclusive'
    return 'success'


def effects(rows, seed):
    n = rows[0]['asked'].shape[1]
    rng = np.random.default_rng(seed)
    freq = np.stack([np.bincount(rng.integers(n,size=n),minlength=n)
                     for _ in range(5000)]).astype('f8')
    def interval(x):
        assert x.shape==(n,) and np.isfinite(x).all()
        return [float(x.mean()),*np.quantile(freq@x/n,[.025,.975]).tolist()]

    def join(chosen):
        return {k: np.column_stack([rows[g][k] for g in chosen]) for k in rows[0]}
    result = dict(gaps={str(g):reduce_row(r) for g,r in rows.items()},
                  pooled=reduce_row(join([0,32])),effects={})
    for a,b in TESTS:
        pair = result['effects'][a+'-'+b] = {}
        delta = {g:r[a]-r[b] for g,r in rows.items()}
        info = {}
        for gap,r in rows.items():
            record = info[str(gap)] = {}
            for term in ('-covered','-won','-reached'):
                x,y = r[a+term][0],r[b+term][0]
                record[term[1:]] = [int((x & ~y).sum()),int((~x & y).sum())]
        pair['changes'] = info
        for name,gaps in [('short',(0,32)),('long',(96,))]:
            if gaps[0] not in rows:
                continue
            change = np.mean([delta[g] for g in gaps],axis=0)
            against_recent = np.mean([rows[g][a][1] for g in gaps],axis=0)
            covered = {str(g):interval(rows[g][a+'-covered'][0].astype(float)
                                       - rows[g][b+'-covered'][0]) for g in gaps}
            point = dict(present=interval(change[0]),missing=interval(change[1]),
                         vsRecent=interval(against_recent),coverage=covered)
            point['verdict'] = decide(point)
            pair[name] = point
        if 96 in rows:
            pair['longer'] = interval(delta[96][0]-(delta[0][0]+delta[32][0])*.5)
    return result


def summarize(all_rows,eligible):
    assert eligible.shape==(N,) and eligible.sum()==ELIGIBLE
    shorter = effects({g:all_rows[g] for g in (0,32)},4431)
    same = {g:{k:v[:,eligible] for k,v in all_rows[g].items()} for g in (0,32)}
    same[96] = all_rows[96]
    matched = effects(same,4432)
    tests = [shorter['effects'][a+'-'+b]['short']['verdict'] for a,b in TESTS[:2]]
    return dict(all=shorter,eligible=matched,
                decision=next(k for k in ('negative','inconclusive','success') if k in tests),
                secondary=matched['effects']['Regroup-Wide']['long']['verdict'])
