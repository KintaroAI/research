"""Open F292 markers, disjoint contexts, and token-weighted F263 controls."""
import numpy as np
from audit257 import load

ARMS = ('Mean','Vector')
TABLES = ('Current','Old','Norm','Direction')
CASES = {'Current':('Current','Current')}
for tag in TABLES[1:]:
    CASES.update({tag+'Input':(tag,'Current'),tag+'Output':('Current',tag),tag+'Both':(tag,tag)})
DEPTHS = (0,3)
SPLITS = dict(first=slice(0,7808),fresh=slice(7830,14017),report=slice(14017,None))
KATE = (8281,9451)


def make(f257,f292):
    stream = np.memmap(f257/'report.bin',mode='r',dtype='<u2')[:-214]
    with np.load(f292/'panel.npz') as p:
        req,blocks,freq,actors = [p[k] for k in ('requests','blocks','freq','actors')]
        np.testing.assert_array_equal(p['rows'].ravel()[p['offset']],stream[req])
    assert len(req)==7830 and len(np.unique(stream[req[:7808]]))==7808
    assert [(stream[req[7808:]]==k).sum() for k in KATE]==[19,3]
    report = 768*np.arange(2048)[:,None]+np.arange(64)
    blocked = np.union1d(blocks,report[:,0]//256)
    keep = np.setdiff1d(np.arange(len(stream)//256),blocked)
    assert len(keep)==3910
    candidates = keep[:,None]*256+np.arange(256)
    ids,loc = np.unique(stream[candidates],return_index=True)
    fresh = candidates.ravel()[loc]
    assert len(ids)==6187 and np.array_equal(stream[fresh],ids)
    positions = np.r_[req,fresh,report.ravel()]
    roots,local = np.unique(positions//64,return_inverse=True)
    rows = stream.reshape(-1,64)[roots]
    offset = local*64+positions%64
    assert len(roots)==9862 and len(positions)==145089
    assert np.array_equal(rows.ravel()[offset],stream[positions])
    for name,n in [('first',5239),('fresh',5014)]:
        target = stream[positions[SPLITS[name]]]
        assert primary(freq,actors,target).sum()==n and freq[target].min()>0
    return dict(positions=positions,roots=roots,rows=rows,offset=offset,freq=freq,actors=actors)


def targets(panel):
    return panel['rows'].ravel()[panel['offset']]


def primary(freq,actors,ids):
    return (freq[ids]>=1000)&~np.isin(ids,actors)


def expected(f263,f292,arm):
    with np.load(f292/('F263'+arm+'.npz')) as markers, np.load(f263/(arm+'.npz')) as archive:
        original = markers['natural'][list(DEPTHS)]
        report = archive['pred'][list(DEPTHS),0].reshape(2,-1)
    return original,report


def matches(panel,f263,f292,arm,pred):
    original,report = expected(f263,f292,arm)
    assert pred.shape==(2,145089)
    np.testing.assert_array_equal(original,pred[:,:7830])
    agreement = (report==pred[:,SPLITS['report']]).mean(1)
    assert agreement.min()>=.99
    with np.load(f263/(arm+'.npz')) as a:
        np.testing.assert_array_equal(a['ids'].ravel(),targets(panel)[SPLITS['report']])
    return agreement.tolist()


def subsets(panel,f292,arm):
    """Only called for scoring. All interventions treat every text row alike."""
    out = {}
    for name,part in SPLITS.items():
        truth = targets(panel)[part]
        count = panel['freq'][truth]
        out[name] = dict(all=count>=0,primary=primary(panel['freq'],panel['actors'],truth),
                         unused=count==0,few=(count>0)&(count<100),hundreds=(count>=100)&(count<1000),
                         thousands=(count>=1000)&(count<10000),common=count>=10000)
    first = targets(panel)[SPLITS['first']]
    with np.load(f292/('F259'+arm+'.npz')) as old, np.load(f292/('F263'+arm+'.npz')) as new:
        regressed = out['first']['primary']&(old['natural'][0,:7808]==first)&(new['natural'][0,:7808]!=first)
        hits = [(a['pred'][first]==first[:,None,None]).sum((1,2)) for a in (old,new)]
        confirmed = regressed&(hits[0]>=24)&(hits[1]==0)
    assert (regressed.sum(),confirmed.sum())=={'Mean':(870,763),'Vector':(1114,999)}[arm]
    out['first'].update(regressed=regressed,confirmed=confirmed)
    return out


def tally(before,hit,ranks,ties):
    return dict(n=len(hit),correct=int(hit.sum()),base=int(before.sum()),
                fixed=int((hit&~before).sum()),damaged=int((before&~hit).sum()),
                accuracy=float(hit.mean()) if len(hit) else None,
                median_rank=float(np.median(ranks)) if len(hit) else None,
                top5=int((ranks<=5).sum()),tied_top=int(((ranks==1)&(ties>1)).sum()))


def outcome(stats):
    first,fresh,report = (stats['leaf'][k] for k in SPLITS)
    root = stats['root']['report']
    reg = first['regressed']
    checks = dict(repair=reg['fixed']*4>=reg['n'])
    for k,group in [('first',first),('fresh',fresh)]:
        g = group['primary']
        checks[k+'_gain'] = (g['fixed']-g['damaged'])*100>=3*g['n']
        checks[k+'_damage'] = g['damaged']*100<=g['base']
    for k,group in [('leaf',report),('root',root)]:
        g = group['all']
        checks[k+'_accuracy'] = (g['base']-g['correct'])*200<=g['n']
    g = root['spans']
    checks['root_exact'] = (g['base']-g['correct'])*50<=g['n']
    return dict(checks=checks,decision='success' if all(checks.values()) else 'negative')


def measure(panel,groups,baseline,bank):
    truth = targets(panel)
    stats = {}
    for d,label in enumerate(('leaf','root')):
        step = stats[label] = {}
        before = baseline[d]==truth
        pred,ranks,ties = bank[d].T
        correct = pred==truth
        for name,part in SPLITS.items():
            x,y,r,t = [a[part] for a in (before,correct,ranks,ties)]
            summary = step[name] = {key:tally(x[mask],y[mask],r[mask],t[mask])
                                    for key,mask in groups[name].items()}
            if name=='report':
                for k,n in [('leaves',8),('spans',64)]:
                    old,new = [v.reshape(-1,n).all(1) for v in (x,y)]
                    summary[k] = dict(n=len(old),base=int(old.sum()),correct=int(new.sum()),
                                      fixed=int((~old&new).sum()),damaged=int((old&~new).sum()))
        for token in KATE:
            idx = np.flatnonzero(truth[7808:7830]==token)+7808
            step[str(token)] = dict(positions=panel['positions'][idx].tolist(),
                                    chosen=pred[idx].tolist(),ranks=ranks[idx].tolist(),
                                    correct=int(correct[idx].sum()))
    return dict(**stats,**outcome(stats))


def examples(panel,f257,before,after):
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    def text(ids):
        return b''.join(pieces[i] for i in ids).decode('utf8','backslashreplace')
    truth = targets(panel)
    answer = {}
    for name,part in SPLITS.items():
        d = int(name=='report')
        x,y,t = before[d,part],after[d,part],truth[part]
        addr = panel['positions'][part]
        for k,mask in [('fixed',(x!=t)&(y==t)),('damaged',(x==t)&(y!=t))]:
            selected = np.flatnonzero(mask)
            selected = selected[np.argsort(addr[selected])[:3]]
            items = answer[name+'_'+k] = []
            for i in selected:
                leaf = int(panel['offset'][part][i])//8
                items.append(dict(address=int(addr[i]),position=int(addr[i]%8)+1,
                    context=text(panel['rows'].reshape(-1,8)[leaf]),
                    ids=[int(z[i]) for z in (t,x,y)],
                    values=[text([z[i]]) for z in (t,x,y)]))
    return answer
