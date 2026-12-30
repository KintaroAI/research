"""F451. Pair all methods by story, keeping candidate sets separate from choices."""
import numpy as np

from runstream_tree import ARMS,ONLINE,FIELDS,BLOCK,SIZE,SNAPSHOTS,budget
from repfold_probe import reduce_row

eq = np.testing.assert_array_equal


def work(arm,ledger):
    totals = {k:int(col.sum()) for k,col in zip(FIELDS,ledger.T,strict=True)}
    # Static reports aggregate work over the seven independently built snapshots.
    cols = dict(zip(FIELDS,ledger.T,strict=True))
    dots = cols['projected']+cols['align']
    totals.update(largest=int(cols['largest'].max()),
                  dots=int(dots.sum()),worst=int(dots.max()),
                  max_remap=int(cols['remapped'].max()),
                  sort_elements=6*totals['split_rows'],sort_groups=6*totals['splits'])
    if arm=='Static':
        totals['once'] = int(dots[-1])
    return totals


def summarize_cost(frames,spaces):
    report = {}
    for arm in ARMS:
        t = frames[arm]
        r = work(arm,t['ledger'])
        r['space'] = spaces[arm]
        report[arm] = r
        if arm in ONLINE:
            eq(t['wave64'][:,1]//BLOCK,[32,16,8,4,2,1,1])
            assert r['rebuilt']==57
    assert report['Static']['once']==SIZE*13*7
    return report


def prefix(routes,source):
    """Only count histories whose true source has arrived."""
    rows = {}
    for n in SNAPSHOTS:
        include = (source>=0)&(source<n)
        a = str(n)+'-'
        hits = lambda k: int((routes[a+k][include]==source[include,None]).any(1).sum())
        rows[str(n)] = dict(examples=int(include.sum()),reached=hits('visited'),
                            covered=hits('final'),dots=sum(budget(n)))
    return rows


def report_prefix(records):
    rows = {a:{} for a in ARMS}
    for a in ARMS:
        for key,first in records[0][a].items():
            second = records[1][a][key]
            assert first['dots']==second['dots']
            rows[a][key] = {k:(v if k=='dots' else v+second[k]) for k,v in first.items()}
    return rows


def align(records,expected):
    ids = np.concatenate([r['asked'] for r in records])
    have = np.concatenate([r['source'] for r in records])>=0
    order = np.lexsort((ids,~have)).reshape(2,-1)
    eq(ids[order],np.tile(expected,(2,1)))
    assert have[order][0].all() and not have[order][1].any()
    table = {k:np.concatenate([r[k] for r in records])[order] for k in records[0]}
    eq(table['recent'][0],table['recent'][1])
    eq(table['located'][0],table['located'][1])
    for name in ARMS:
        assert not table[name+'-reached'][1].any()
        assert not (table[name+'-won'] & ~table[name+'-covered']).any()
        assert not (table[name+'-covered'] & ~table[name+'-reached']).any()
    return table


def decide(row,cheap):
    a,b,c,d,e = [row[k] for k in ('keep95','keep90','coverage','missing','relative')]
    if not cheap or a[0]<0 or c[0]<-.02 or min(d[0],e[0])<=-.001:
        return 'negative'
    if b[1]<0 or c[1]<-.05 or min(d[1],e[1])<=-.001:
        return 'inconclusive'
    return 'success'


def effects(table,cost):
    n = table['source'].shape[1]
    rng = np.random.default_rng(4511)
    counts = np.asarray([np.bincount(rng.integers(n,size=n),minlength=n)
                         for _ in range(5000)],dtype='f8')
    def ci(x):
        return [float(x.mean()),*np.percentile(counts@x/n,[2.5,97.5]).tolist()]
    rows = {}
    x = table['Static']
    for k in ONLINE:
        y = table[k]
        coverage = table[k+'-covered'][0].astype(float)-table['Static-covered'][0]
        r = dict(keep95=ci(y[0]-.95*x[0]),keep90=ci(y[0]-.90*x[0]),
                 delta=ci(y[0]-x[0]),relative=ci(y[1]-x[1]),
                 coverage=ci(coverage),missing=ci(y[1]),present=ci(y[0]))
        r['retained'] = float(y[0].mean()/x[0].mean())
        if k in ('Log','Align'):
            cheap = cost[k]['dots']*4 <= cost['Log']['reset']
            if k=='Align':
                cheap &= cost[k]['dots']*2 <= cost['Log']['dots']
            r.update(cheap=cheap,verdict=decide(r,cheap))
        rows[k] = r
    return rows


def ages(table):
    rows = {}
    n = table['source'][0]
    for lo,hi in ((0,32),(32,48),(48,56),(56,60),(60,64)):
        take = (n>=lo*BLOCK)&(n<hi*BLOCK)
        group = {k:r[:,take] for k,r in table.items()}
        rows[str(lo)+'-'+str(hi)] = reduce_row(group)['present']
    return rows


def summarize(data,steps,cost):
    rows = report_prefix(steps)
    overall = reduce_row(data)
    for k in ARMS:
        assert rows[k][str(SIZE)]['covered']==overall['present'][k+'-covered']
    result = effects(data,cost)
    return dict(prefix=rows,cost=cost,ages=ages(data),aggregate=overall,effects=result,
                decision=result['Log']['verdict'],secondary=result['Align']['verdict'])


def timing(record):
    def stats(x):
        return [float(min(x)),float(np.median(x)),float(max(x))]
    answer = {}
    for arm in ARMS:
        trials = [sample[arm] for bank in record for sample in bank]
        assert len(trials)==6
        kinds = dict(queries=[stats(v) for v in zip(*(t['queries'] for t in trials),strict=True)],
                     total=stats([sum(t['waves'])+t['initial'] for t in trials]),
                     worst=stats([max(t['waves']) for t in trials]))
        if arm=='Static':
            kinds['once'] = stats([t['waves'][-1] for t in trials])
        else:
            kinds['typical'] = stats([np.median(t['waves']) for t in trials])
        answer[arm] = kinds
    return answer
