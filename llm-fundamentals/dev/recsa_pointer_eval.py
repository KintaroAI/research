"""F544. Full vocabulary test, paired stories, stratified sampling."""
import numpy as np
import torch

from recsa_pointer_model import batch,read,LN2


@torch.no_grad()
def forecasts(lm,emb,data,heads,meta,control=False):
    raw={}
    def put(key,x):
        raw.setdefault(key,[]).append(x.detach().cpu().numpy())
    panel={k:batch(v) for k,v in data.items()}
    for i,tokens in enumerate(panel['Rare']['text'].split(32)):
        sel=slice(i*32,i*32+32)
        h,ent,y,z=read(lm,tokens)
        put('hidden',h)
        put('entropy',ent)
        put('Recent',-y/LN2)
        put('truth',tokens[:,-32:].short())
        put('Recent_top',z.float().argmax(2).short())
        put('logz',z.double().logsumexp(2))
        put('maximum',z.amax(2).half())
        if control:
            continue
        prob=z.double().softmax(2)
        for label,g in panel.items():
            for name,head in heads.items():
                wrong=name=='Wrong'
                prefix=label+'_'+name
                words=g['wrong' if wrong else 'records'][sel]
                cos=g['broken' if wrong else 'cos'][sel]
                gate,mass=head(emb,h,ent,tokens[:,95:-1],words,cos)
                ids=words.flatten(1)[:,None].expand(-1,32,-1)
                if name!='Count':
                    put(prefix+'_z',z.gather(2,ids).half())
                put(prefix+'_copy',(ids==tokens[:,-32:,None]).any(2))
                coeff=gate.double().sigmoid()
                put(prefix+'_gate',coeff)
                # Use CPU scatter for consistent addition order at repeated IDs.
                out=(prob*(1-coeff[:,:,None])).cpu()
                out.scatter_add_(2,ids.cpu(),(mass.double()*coeff[:,:,None]).cpu())
                assert (out.sum(2)-1).abs().max()<5e-7
                cost=-out.gather(2,tokens[:,-32:,None].cpu()).squeeze(-1).log2()
                put(prefix,cost)
                put(prefix+'_top',out.argmax(2).short())
    scores={k:np.concatenate(v) for k,v in raw.items()}
    np.testing.assert_array_equal(scores['Recent'],meta['suffix'])
    if not control:
        scores.update(meta)
    return scores


def decide(m,ratio):
    if (ratio<.60 or m['present'][0]<.010 or m['missing'][0]<-.003
            or min(m[k][0] for k in ('Count','Wrong'))<.003):
        return 'negative'
    if m['missing'][1]<-.003 or min(m[k][1] for k in ('balanced','Count','Wrong'))<=0:
        return 'inconclusive'
    return 'success'


def pairs(a):
    n=len(a['ask'])//2
    ix=[]
    for present in (True,False):
        selected=np.where(a['present']==present)[0]
        ids=selected[np.argsort(a['ask'][selected])]
        np.testing.assert_array_equal(a['ask'][ids],np.arange(n))
        ix.append(ids)
    np.testing.assert_array_equal(a['shard'][ix[0]],a['shard'][ix[1]])
    return np.array(ix)


def boot(s,m):
    rng=np.random.default_rng(5443)
    draw=np.zeros((5000,len(m)))
    for v in np.unique(s):
        part=np.where(s==v)[0]
        # Same story indices for each method and both banks.
        idx=part[rng.integers(0,len(part),(5000,len(part)))]
        for j,value in enumerate(m.values()):
            draw[:,j]+=value[idx].sum(1)
    ab=np.quantile(draw/len(s),[.025,.975],axis=0)
    return {k:[float(x.mean()),float(l),float(u)] for (k,x),(l,u) in zip(m.items(),ab.T)}


def describe(a,ids,k):
    cost=a[k][ids]
    base=a['Recent'][ids]
    row=dict(cost=float(cost.mean()),saved=float((base-cost).mean()),
             harmed=int((cost.sum(1)>base.sum(1)).sum()))
    if k!='utility':
        row['first']=int((a[k+'_top'][ids]==a['truth'][ids]).sum())
    if k not in ('Recent','utility'):
        mask=a[k+'_copy'][ids]
        row.update(repeated=int(mask.sum()),gate=float(a[k+'_gate'][ids].mean()),
                   repeated_gain=float((base-cost)[mask].mean()),other_gain=float((base-cost)[~mask].mean()))
    return row


def statistics(a):
    ix=pairs(a)
    result={}
    for label in ('Rare','Fold'):
        names={n:label+'_'+n for n in ('Pointer','Count','Wrong')}
        report={k:[describe(a,j,v) for j in ix] for k,v in dict(names,Recent='Recent',Utility='utility').items()}
        gain={k:(a['Recent']-a[v])[ix].mean(-1) for k,v in names.items()}
        p=gain['Pointer']
        diffs=dict(present=p[0],missing=p[1],balanced=p.mean(0),
                   Count=(p-gain['Count']).mean(0),Wrong=(p-gain['Wrong']).mean(0))
        intervals=boot(a['shard'][ix[0]],diffs)
        ratio=float(p.mean()/(a['Recent']-a['utility']).mean()) if label=='Rare' else None
        result[label]=dict(rows=report,ci=intervals,ratio=ratio,
                           decision=decide(intervals,ratio if label=='Rare' else 1))
    return result
