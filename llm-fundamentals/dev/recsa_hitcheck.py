"""F520. Reuse the open F452 Gap16K inputs. Never give labels to the ranker."""
import numpy as np
import torch
from recsa_mentions import panel
import recsa_index as tree
import recsa_locator as locator
import recsa_transfer as prior
from subword_common import stream

EQ = np.testing.assert_array_equal


def stories(f452,f514,f257,lex):
    with np.load(f452/'outputs.npz') as ref, np.load(f514/'outputs.npz') as oracle:
        data = {k:ref[k] for k in ('ids','cue','text','insert','q','chosen')}
        EQ(data['text'].reshape(-1),stream(f257,'train')[360_000_000:365_898_240])
        x,q,cue = prior.history(data,'Gap16384',True)
        positions,keys,queries,borders = panel(x,q,lex,True)
        EQ(positions,ref['Gap16384_positions'])
        EQ(borders,ref['Gap16384_borders'])
        assert len(cue)==384 and len(positions)==245130 and np.diff(borders).min()>=8
        assert all(cue[i] in positions[a:b] for i,(a,b) in enumerate(zip(borders,borders[1:])))
        for key in ('chosen','cue','insert','tgt'):
            EQ(oracle[key],ref[key])
        EQ(oracle['q'],q)
        a,b,c,d = oracle['True128_scores'].reshape(-1,4).T
        solved = (a>b)&(d>c)
        assert solved.sum()==297
    fields = dict(cue=cue,positions=positions,borders=borders,oracle=solved,insert=data['insert'])
    return (keys,queries,borders),fields


def rank(model,keys,queries,borders):
    k,h = [locator.embed(model,w,side)[0] for side,w in enumerate([keys,queries])]
    src = torch.as_tensor(np.repeat(np.arange(len(h)),np.diff(borders)),device='cuda')
    scores = (k*h[src]).sum(1).cpu().numpy()
    assert np.isfinite(scores).all()
    scan = locator.choose(dict(Learned=scores),borders)['Learned']
    index = k.cpu().numpy()
    search = h.cpu().numpy()
    group,cost = tree.lookup(index,search,borders,0,'Group')
    return dict(remote=scores,keys=index,queries=search,Scan=scan,Group=group,work=cost)


def reference(f452,base,fields):
    with np.load(f452/'outputs.npz') as old:
        for field in ('keys','queries','remote','work'):
            EQ(base[field],old['Gap16384_'+field])
        for field,key,hits in [('Scan','exact',132),('Group','tree',112)]:
            picked = base[field][:,0]
            EQ(picked,old['Gap16384_'+key])
            assert (fields['positions'][picked]//8==fields['cue']//8).sum()==hits


def describe(pos,cue,insert,oracle,work):
    hit = pos//8==cue[:,None]//8
    first = hit[:,0]
    filler = (pos[:,0]>=insert)&(pos[:,0]<insert+15360)
    return dict(hits=int(first.sum()),exact=int((pos[:,0]==cue).sum()),eight=int(hit.any(1).sum()),
                oracle=int((first&oracle).sum()),oracle8=int((hit.any(1)&oracle).sum()),
                filler=int((~first&filler).sum()),prefix=int((~first&~filler).sum()),
                work=int(work.sum())),first


def contrast(a,b):
    delta = a.astype(int)-b.astype(int)
    s = np.random.default_rng(5202).choice(delta,size=(5000,len(a))).sum(1)
    return [int(delta.sum()),*np.percentile(s,[2.5,97.5]).tolist()]


def decision(gains):
    if min(v[0] for v in gains.values())<12:
        return 'negative'
    return 'success' if min(v[1] for v in gains.values())>0 else 'inconclusive'


def checks():
    d = {'Base':[12,1,24],'Random':[12,0,22]}
    assert decision(d)=='inconclusive'
    d['Random'] = [15,2,25]
    assert decision(d)=='success'
    d['Base'] = [11,1,20]
    assert decision(d)=='negative'
    assert contrast(np.ones(30),np.zeros(30))==[30,30,30]
    v = np.array([8,8,8])
    r,_ = describe(np.array([[15,14],[20,8],[24,25]]),v,v*3,v>0,v)
    assert r==dict(hits=1,exact=0,eight=2,oracle=1,oracle8=2,filler=1,prefix=1,work=24)
    return 5


def summarize(views,fields):
    summary,gains = {},{}
    for method in ('Scan','Group'):
        scores,hits = {},{}
        for arm,row in views.items():
            cost = np.diff(fields['borders']) if method=='Scan' else row['work']
            scores[arm],hits[arm] = describe(fields['positions'][row[method]],fields['cue'],
                                            fields['insert'],fields['oracle'],cost)
        summary[method] = scores
        gains[method] = {v:contrast(hits['Hard'],hits[v]) for v in ('Base','Random')}
    return dict(summary=summary,gains=gains,decision=decision(gains['Scan']))
