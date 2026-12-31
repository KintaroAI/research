"""F499. Chronological RecSA with switchable position and summary mass."""
import math
import numpy as np
import torch
import recsa_core as core


VARIANTS = ('Rank','Pooled','RankCount','Absolute','AbsoluteCount','Adapted')
ALL = ('Full',*VARIANTS)


def read(q,k,v,rot,arm,pool=None,record=False,check=False,chunk=256):
    assert (pool is not None)==(arm in ('Pooled','Adapted')) and arm in VARIANTS
    if arm.startswith('Absolute'):
        q,k = (core.rotate(a,*rot[:,:a.size(-2)]) for a in (q,k))
        rot = torch.zeros_like(rot[:,:64])
        rot[0].fill_(1)
    count = arm.endswith('Count')
    keys,values,_ = core.build(k,v,pool,8,8)
    results,work = [],[]
    for t in torch.arange(q.size(-2),device=q.device).split(chunk):
        levels,logits = [],[]
        stats = []
        for lvl,ix,score,valid,kept in core.candidates(keys,q.index_select(-2,t),t,rot,8,8):
            if count:
                score = score + lvl*math.log(8)
            logits.append(score.masked_fill(~kept,-torch.inf))
            levels.append((lvl,ix))
            if record or check:
                stats.append(torch.stack([valid.sum(-1),kept.sum(-1)],-1))
            if check:
                # Rebuild the sorted partition. An overlap or a gap will break a boundary.
                assert not torch.any(kept & ~valid)
                assert not torch.any(kept & ((ix+1)*8**lvl>t[:,None]+1))
        if check:
            starts = torch.cat([ix*8**lvl for lvl,ix in levels],-1)
            size = torch.cat([torch.full_like(ix,8**lvl) for lvl,ix in levels],-1)
            mask = torch.cat(logits,-1).isfinite()
            vals,idx = starts.masked_fill(~mask,q.size(-2)).sort(-1)
            sizes = (size*mask).gather(-1,idx)
            assert torch.equal((sizes.cumsum(-1)-sizes)[sizes>0],vals[sizes>0])
            assert (sizes.sum(-1)==t+1).all()
        if record:
            w = torch.stack(stats,-2)
            assert torch.equal(w,w[:1,:1].expand_as(w))
            work.append(w[0,0])
        weights = torch.cat(logits,-1).softmax(-1)
        y = 0.
        for (lvl,ix),a in zip(levels,weights.split([v.size(-1) for v in logits],-1),strict=True):
            y = y+(a.unsqueeze(-1)*core.gather(values[lvl],ix)).sum(-2)
        results.append(y)
    y = torch.cat(results,-2)
    return y,torch.cat(work).cpu().numpy().astype('i2') if record else None


def logits(model,ids,arm,pools,positions=None,record=False,check=False):
    x = model.table(ids)
    work = []
    for i,layer in enumerate(model.layers):
        if arm=='Full':
            x = layer(x,model.rot)
            continue
        pool = pools[i] if arm in ('Pooled','Adapted') else None
        y,w = read(*core.qkv(layer,x),model.rot,arm,pool,record,check)
        if record:
            work.append(w)
        x = core.update(layer,x,y)
    h = model.norm(x)
    if positions is not None:
        h = h[torch.arange(len(ids),device=ids.device),positions]
    return model.read(h),np.stack(work) if work else None


def won(scores):
    return (scores[:,0,0]>scores[:,0,1]) & (scores[:,1,1]>scores[:,1,0])


def interval(x):
    draw = np.random.default_rng(4991).integers(len(x),size=(5000,len(x)))
    return [float(x.mean()),*np.quantile(x[draw].mean(1),[.025,.975]).tolist()]


def compare(a,b):
    cost = a['bits']-b['bits']
    error = b['right']*1.-a['right']
    change = a['choice']!=b['choice']
    return dict(bits=interval(cost.mean(1)),error=interval(error.mean(1)),
                wins=interval((a['wins']*1.-b['wins'])*len(a['wins'])),
                changed=int(change.sum()),kept=int((a['wins']&b['wins']).sum()))


def decision(d,wins,baseline,primary):
    if 10*wins<9*baseline:
        return 'negative'
    if primary:
        if -d['bits'][0]<.05:
            return 'negative'
        certified = d['bits'][2]<0
    else:
        if d['bits'][0]>=.02 or d['error'][0]>=.005:
            return 'negative'
        certified = d['bits'][2]<.02 and d['error'][2]<.005
    return 'success' if certified else 'inconclusive'


def report(raw):
    rows,summary,guards = {},{},{}
    for arm in ALL:
        bits,choice,scores,first = (raw[arm+'_'+key] for key in ('bits','choice','scores','first'))
        assert np.isfinite(scores).all() and np.isfinite(bits).all()
        wins,right = won(scores),choice==raw['target']
        a = rows[arm] = dict(bits=bits,choice=choice,right=right,wins=wins)
        summary[arm] = dict(bits=float(bits.mean()),correct=int(right.sum()),
                            pairs=int(wins.sum()),first=int((first==raw['tgt']).sum()))
        if arm=='Full':
            continue
        for base in ['Full']+(['Rank'] if arm!='Rank' else []):
            summary[arm][base] = compare(a,rows[base])
        guards[arm] = decision(summary[arm]['Full'],int(wins.sum()),summary['Full']['pairs'],False)
    main = summary['AbsoluteCount']
    primary = decision(main['Rank'],main['pairs'],summary['Rank']['pairs'],True)
    return dict(summary=summary,primary=primary,replacement=guards)
