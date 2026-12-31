"""F465. Training material and causal retrieval for permission calibration."""
import numpy as np
import torch
import recsa_practice as plan
import recsa_mentions as corpus
import recsa_relevance as near
import recsa_types as task
import recsa_permission as fit
from subword_common import stream

COUNT = 4096
START = 305000000


def inputs(f257,f446,lex,ref):
    text = stream(f257,'train')
    record = np.load(f446/'LearnedResume-train.npz')
    select = (record['target']>=1024)&(record['target']-record['left']-129>=512)
    select &= lex['labels'][text[record['b']]]>0
    picked = np.flatnonzero(select)[:COUNT]
    assert len(picked)==COUNT
    made = {k:record[k][picked] for k in ('a','b','target','start','left','gap','cut')}
    straight,broken = plan.batch(text,made)
    idx,plain = [],[]
    for start in range(START,len(text)-4097,4097):
        pos = np.flatnonzero(lex['labels'][text[start+2048:start+4097]]!=0)
        if pos.size:
            idx.append(start)
            plain.append(2048+int(pos[0]))
        if len(idx)==COUNT:
            break
    assert len(plain)==COUNT
    raw = text[np.array(idx)[:,None]+np.arange(4097)]
    x = np.concatenate((broken,straight,raw))
    cut = np.r_[made['target'],made['target'],plain]
    y = x[np.arange(len(x)),cut]
    assert (lex['labels'][y]>0).all()
    np.testing.assert_array_equal(y[:COUNT],y[COUNT:2*COUNT])
    last = x[np.arange(len(x))[:,None],cut[:,None]+np.arange(-64,0)].astype('u2')
    held = set()
    for label in ('Lead4096','Gap4096','Lead16384','Gap16384'):
        for s in ref[label+'_Recent_ids'].reshape(-1,1024):
            held.add(s[-64:].tobytes())
    for row in stream(f257,'report')[:120*16385].reshape(120,16385):
        for j in range(len(row)-128,len(row)):
            held.add(row[j-64:j].tobytes())
    assert not any(k.tobytes() in held for k in last)
    assert len({x[i,:p].tobytes() for i,p in enumerate(cut)})==len(x)
    return x,cut,dict(picked=picked,plain=np.array(idx),end=cut,y=y)


def collect(x,stop,lex):
    a,k,q = corpus.one(x,stop-1,lex)
    b,h = near.near(x,stop-1,lex)
    return np.r_[a,b],np.vstack((k,h)),q,len(a)


def batch(x,cut,lex,model):
    records = [collect(seq,pos,lex) for seq,pos in zip(x,cut,strict=True)]
    _,views,query,_ = zip(*records)
    keys = task.fixed(model,np.concatenate(views),0)
    asks = task.fixed(model,np.stack(query),1)
    positions,scores,names,log = [],[],[],[]
    left = 0
    for j,(slots,v,q,n) in enumerate(records):
        block = keys[left:left+len(slots)]
        sim = (block*asks[j]).sum(1)
        left += len(slots)
        pos = int(slots[sim[:n].argmax()]) if n else -1
        far = float(sim[:n].max()) if n else -2.
        close = float(sim[n:].max()) if n<len(sim) else -2.
        w = 0. if not n else 1. if n==len(sim) else 1./(1.+np.exp((close-far)/.07))
        names.append(pos)
        log.append([w,far,close,n,len(sim)])
        positions.append(slots)
        scores.append(sim)
    a = np.stack([seq[t-1024:t] for seq,t in zip(x,cut)])
    b = a.copy()
    for i,p in enumerate(names):
        if p>=0:
            assert p+24<cut[i]-32
            b[i,-81:-32] = x[i,p-24:p+25]
    return a,b,dict(log=np.array(log),addr=np.array(names),slots=np.concatenate(positions),
                    sim=np.concatenate(scores))


def fitdata(x,cut,lex,model,reader,subset,check=False):
    rows = []
    for i in range(0,len(x),128):
        now = slice(i,i+128)
        a,b,obs = batch(x[now],cut[now],lex,model)
        if check:
            mod = x[now].copy()
            changed = np.arange(mod.shape[1])>=cut[now,None]
            mod[changed] = (mod[changed]+453)%10000
            aa,bb,of = batch(mod,cut[now],lex,model)
            for u,v in [(a,aa),(b,bb)]+[(obs[k],of[k]) for k in obs]:
                np.testing.assert_array_equal(u,v)
        z = torch.stack([task.read(reader,v) for v in (a,b)])
        local,copy = z.double().softmax(2)
        w = torch.tensor(obs['log'][:,0],device='cuda')
        feature,alt = fit.explain(local,copy,w,subset)
        targets = torch.tensor(x[now][np.arange(len(a)),cut[now]].astype('i8'),device='cuda')
        pair = torch.stack([v.gather(1,targets[:,None])[:,0] for v in fit.endpoints(local,alt,w)],1)
        rows.append(dict(obs,inputs=np.stack([a,b],1),raw=z.transpose(0,1).contiguous().view(torch.int16).cpu().numpy(),
                         x=feature.cpu().numpy(),prob=pair.cpu().numpy()))
        if len(rows)%16==0:
            print('Encoded',i+len(a),flush=True)
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
