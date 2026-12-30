"""F293. Make cue edits and score complete, equally sized cases."""
import numpy as np

SEED = 2931
TAILS = dict(Full=544,Tail=32,Recent=48,Packed=470)


def names(rows,ids):
    contexts,labels,cues = [],[],[]
    for row,x in zip(rows,ids,strict=True):
        end = row['lo'][0][0]
        assert end>=544 and np.all(np.array(row['lo'])==end) and np.all(np.array(row['end'])==end+1)
        y = x[:,0,end-544:end]
        np.testing.assert_array_equal(x[:,1,end-544:end],y)
        np.testing.assert_array_equal(x[0,:,end],x[1,:,end])
        cue = row['cue'][0][0]-(end-544)
        assert 0<=cue<512 and np.flatnonzero(y[0]!=y[1]).tolist()==[cue]
        assert 543-cue==row['token_gap'] and x[0,0,end]!=x[0,1,end]
        contexts.append(y)
        labels.append(x[:,:,end])
        cues.append(cue)
    return np.stack(contexts),np.stack(labels),np.array(cues)


def hits(x):
    return (x[:,0,0]>x[:,0,1])&(x[:,1,1]>x[:,1,0])


def influence(x):
    return ((x[:,0,0]-x[:,0,1])-(x[:,1,0]-x[:,1,1]))/2


def interval(v):
    rng = np.random.default_rng(SEED)
    samples = np.concatenate([v[rng.integers(len(v),size=(100,len(v)))].mean(1) for _ in range(50)])
    return dict(estimate=float(v.mean()),ci95=np.quantile(samples,[.025,.975]).tolist())


def statistics(scores,targets,archive,cues):
    w = hits(scores['Full']['names'])
    means = {}
    for k,t in scores.items():
        h = hits(t['names'])
        assert len(h)==512 and t['cost'].shape==t['pred'].shape==targets.shape==(2048,32)
        means[k] = dict(bits=float(t['cost'].mean()),first=float(t['cost'][:,0].mean()),
                        accuracy=float((t['pred']==targets).mean()),paired=int(h.sum()),
                        retained=int((w&h).sum()),median=float(np.median(influence(t['names']))),
                        by_group=[int(s.sum()) for s in np.split(h,[128,256])])
    for k,x in archive.items():
        packets = x['names'].reshape(512,2,8,-1)
        changed = np.any(packets[:,0]!=packets[:,1],axis=-1)
        assert not (changed & (np.arange(8)!=cues[:,None]//64)).any()
        means[k]['different'] = int(changed.any(1).sum())
        means[k]['bytes'] = x['text'].nbytes//2048+56
        if 'restored' in x:
            same = x['restored'].reshape(512,2,-1)==x['original']
            ok = same[np.arange(512),:,cues]
            means[k+'Open']['cue'] = float(ok.mean())
            means[k+'Open']['cue_both'] = int(ok.all(1).sum())
    return means


def compare(scores,k,reference):
    a,b = scores[k],scores[reference]
    return dict(bits=interval((b['cost']-a['cost']).mean(1)),
                names=interval(hits(a['names']).astype(float)-hits(b['names'])))


def summary(scores,targets,archive,cues):
    stats = statistics(scores,targets,archive,cues)
    assert stats['Tail']['paired']==0 and np.all(influence(scores['Tail']['names'])==0)
    gap = stats['Tail']['bits']-stats['Full']['bits']
    qualified = gap>0 and stats['Full']['paired']>=256
    paired,verdicts = {},{}
    for name in archive:
        refs = [*TAILS,'Mean',name+'Swap',name+'Reverse',name+'Zero']
        if name+'Open' in scores:
            refs.append(name+'Open')
        paired[name] = {k:compare(scores,name,k) for k in refs if k!=name}
        natural = (all(paired[name][k]['bits']['ci95'][0]>0 for k in ('Tail','Recent',name+'Swap'))
                   and paired[name]['Tail']['bits']['estimate']>=.5*gap)
        recall = stats[name]['retained']*2>=stats['Full']['paired'] and stats[name]['median']>0
        outcome = 'success' if natural and recall else 'negative'
        verdicts[name] = dict(cost=natural,recall=recall,decision=outcome if qualified else 'inconclusive')
    return dict(stats=stats,paired=paired,verdicts=verdicts,qualified=qualified,
                decision=verdicts['Mean']['decision'])
