"""F296. Scheduled replacements and paired tests of types, occurrences and old packets."""
import numpy as np

from audit257 import load
from integrity_panel import bands,KATE

FITS = ('Uniform','Freeze')
READERS = ('F259','Reference',*FITS)
STEPS = 30000
SEED = 2961
CHECKPOINTS = (0,500,2000,5000,10000,20000,30000)


def injections():
    rng = np.random.default_rng(SEED)
    pos = rng.integers(64,size=(STEPS,32))
    ids = rng.integers(10000,size=(STEPS,32))
    assert np.unique(pos).size==64 and np.unique(ids).size==10000
    return dict(pos=pos,ids=ids)


def exposure(train,starts,draws,n,uniform):
    rows = np.lib.stride_tricks.sliding_window_view(train,64)
    source = np.zeros(10000,dtype='i8')
    for ix in np.array_split(starts[:n],30):
        source += np.bincount(rows[ix].ravel(),minlength=10000)
    if not uniform:
        return dict(source=source,added=np.zeros_like(source),removed=np.zeros_like(source),
                    actual=source.copy(),positions=np.zeros(64,dtype='i8'),changed=0)
    pos,ids = draws['pos'][:n],draws['ids'][:n]
    old = train[starts[:n]+pos]
    added,removed = [np.bincount(x.ravel(),minlength=10000) for x in (ids,old)]
    planted = source-removed+added
    assert planted.min()>=0 and source.sum()==planted.sum()==n*32*64
    return dict(source=source,added=added,removed=removed,actual=planted,
                positions=np.bincount(pos.ravel(),minlength=64),changed=np.count_nonzero(ids!=old))


def groups(p):
    return bands(p['freq'],p['actors'])


def summary_exposure(exposures,p,uniform):
    added = exposures['added']
    used = exposures['actual']
    by_type = {}
    for key,mask in groups(p).items():
        x = used[mask]
        by_type[key] = dict(ids=len(x),min=int(x.min()),median=float(np.median(x)),
                            max=int(x.max()),total=int(x.sum()),absent=int((x==0).sum()))
    return dict(changed=int(exposures['changed']) if uniform else 0,
                replacements=int(added.sum()) if uniform else 0,
                minimum_added=int(added.min()) if uniform else 0,
                maximum_added=int(added.max()) if uniform else 0,by_type=by_type)


def comparison(old,current,truth,target=.98):
    match = int((old==current).sum())
    correctness = int(((old==truth)==(current==truth)).sum())
    assert match>=.90*old.size and correctness>=target*old.size
    return dict(n=old.size,choice=match/old.size,correctness=correctness/old.size,
                differences=old.size-match,correctness_changes=old.size-correctness)


def cross(p,banks,f292):
    out = {}
    truth = p['rows'].ravel()[p['offset']]
    for tag,source in [('F259','F259'),('Reference','F263')]:
        fresh = banks[tag]
        with np.load(f292/(source+'Mean.npz')) as old:
            scores = out[tag] = dict(
                synthetic=comparison(old['pred'],fresh['pred'],np.arange(10000)[:,None,None]),
                leaf=comparison(old['natural'][0],fresh['natural'][0],truth))
            if tag=='Reference':
                scores['root'] = comparison(old['natural'][3],fresh['natural'][3],truth,.95)
    hits = [(banks[k]['pred']==np.arange(10000)[:,None,None]).sum((1,2)) for k in ('F259','Reference')]
    out['losses'] = int((groups(p)['primary']&(hits[0]>=24)&(hits[1]==0)).sum())
    assert abs(out['losses']-810)<=40
    return out


def legacy(p,data):
    truth = p['rows'].ravel()[p['offset']]
    key = truth[:7808]
    initial = data['natural'][0]==truth
    actual = data['legacy']==truth
    summary = {}
    for label,mask in groups(p).items():
        ix = np.flatnonzero(mask[key])
        old,x = initial[ix],actual[ix]
        summary[label] = dict(n=len(x),correct=int(x.sum()),accuracy=float(x.mean()) if len(x) else None,
                              better=int((x&~old).sum()),worse=int((old&~x).sum()))
    for k in KATE:
        summary[str(k)] = int(actual[7808:][truth[7808:]==k].sum())
    return summary


def changes(reference,current):
    before = set(reference['primary']['lost_ids'])
    after = set(current['primary']['lost_ids'])
    return dict(prevented=len(before-after),persistent=len(before&after),new=len(after-before),
                reduction=1-len(after)/len(before))


def report_groups(p,baseline,current):
    ids = baseline['ids']
    assert np.array_equal(ids,current['ids'])
    out = {}
    for d in range(4):
        before = baseline['pred'][d,0]==ids
        after = current['pred'][d,0]==ids
        donor = current['pred'][d,1]==ids
        entry = out[str(8<<d)] = {}
        for label,mask in groups(p).items():
            selected = mask[ids]
            x,y = before[selected],after[selected]
            entry[label] = dict(n=len(x),base=int(x.sum()),correct=int(y.sum()),donor=int(donor[selected].sum()),
                                fixed=int((y&~x).sum()),damaged=int((x&~y).sum()))
        a,b = (x.reshape(-1,8<<d).all(1) for x in (before,after))
        entry['spans'] = dict(n=len(a),base=int(a.sum()),correct=int(b.sum()),
                              fixed=int((b&~a).sum()),damaged=int((a&~b).sum()))
    return out


def verdict(steps,ref_lost,lost,natural,report):
    ids = report['64']['all']
    spans = report['64']['spans']
    checks = dict(completed=steps==STEPS,losses=5*lost<=ref_lost,natural=100*natural>=95*5239,
                  tokens=100*(ids['base']-ids['correct'])<=ids['n'],
                  exact=10*(spans['base']-spans['correct'])<=spans['n'],
                  donor=all(10*(x['all']['correct']-x['all']['donor'])>=3*x['all']['n']
                            for x in report.values()))
    return dict(checks=checks,decision='success' if all(checks.values()) else 'negative')


def examples(f257,p,banks,raw):
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    def text(ids):
        return b''.join(pieces[i] for i in ids).decode('utf8','backslashreplace')
    results = {}
    for task in ('natural_leaf','report_root'):
        if task=='natural_leaf':
            truth = p['rows'].ravel()[p['offset'][:7808]]
            read = {k:b['natural'][0,:7808] for k,b in banks.items()}
            context = p['rows'].ravel()
            local = p['offset'][:7808]
            addresses = p['requests'][:7808]
        else:
            truth = raw['Reference']['ids'].ravel()
            read = {k:b['pred'][3,0].ravel() for k,b in raw.items()}
            context = truth
            local = np.arange(len(truth))
            addresses = (local//64)*768+local%64
        before = read['Reference']==truth
        for arm in FITS:
            new = read[arm]==truth
            for kind,mask in [('rescue',new&~before),('damage',before&~new)]:
                ix = np.flatnonzero(mask)
                chosen = ix[np.argsort(addresses[ix])[:4]]
                lines = results[f'{task}_{arm}_{kind}'] = []
                for j in chosen:
                    start = local[j]//8*8
                    ids = dict(target=int(truth[j]),**{k:int(x[j]) for k,x in read.items()})
                    lines.append(dict(position=int(addresses[j]),context=text(context[start:start+8]),
                                      ids=ids,text={k:text([v]) for k,v in ids.items()}))
    return results
