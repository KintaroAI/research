"""F543. Protected predictions before exposing targets, then paired whole-story accounting."""
import math
import numpy as np
import torch
from recsa_protect import TOL
from recsa_contstory import GROUPS,COUNT,REPORT
from recsa_contread import ARMS

BUDGET = .05
METHODS = (*ARMS,'ScanFloor','TreeFloor')


def project(a,r):
    # As in F541, save one common multiplier for all coordinates above the floor.
    t = 2.**(-BUDGET)
    ratio = r/a
    order = ratio.argsort(dim=-1,descending=True,stable=True)
    ca = a.expand_as(r).gather(-1,order).cumsum(-1)
    cr = r.gather(-1,order).cumsum(-1)
    c = ((1.-t+t*ca)/cr).amin(-1,keepdim=True).clamp_max(1.)
    c = torch.where(ratio.amin(-1,keepdim=True)>=t,1.,c)
    q = torch.maximum(t*a,c*r)
    return q,c[...,0]


def forecast(logits):
    z = logits.double()
    normal = z.logsumexp(-1)
    p = (z-normal[...,None]).exp()
    baseline,reads = p[:,:1],p[:,1:]
    guarded,scale = project(baseline,reads)
    worst = -(guarded/baseline).amin(-1).log2()
    error = (guarded.sum(-1)-1.).abs()
    pred = torch.cat((p.argmax(-1),guarded.argmax(-1)),dim=1)
    assert torch.isfinite(worst).all() and torch.isfinite(scale).all()
    assert float(error.max())<=TOL and float(worst.max())<=BUDGET+TOL
    return dict(top=pred,scale=scale,worst=worst,error=error,normal=normal,peak=z.amax(-1)),guarded


def cost(logits,targets,prior,guarded):
    raw = logits.double().gather(-1,targets[:,None,:,None].expand(-1,3,-1,-1))[...,0]
    old = (prior['normal']-raw)/math.log(2.)
    new = -guarded.gather(-1,targets[:,None,:,None].expand(-1,2,-1,-1))[...,0].log2()
    losses = torch.cat((old,new),dim=1)
    assert torch.isfinite(losses).all() and float(losses.min())>=0.
    return {k:v.cpu().numpy() for k,v in dict(prior,loss=losses,raw=raw).items()}


def confidence(x,draws):
    flat = x.reshape(len(draws[0]),-1).mean(1)
    trials = flat[draws].mean(1)
    return [float(flat.mean()),*np.percentile(trials,[2.5,97.5]).tolist()]


def decision(primary,absent,intact,contrast,repeat,work,exhaustive,half):
    def label(ok,clear):
        return 'negative' if not ok else 'success' if clear else 'inconclusive'
    safe = min(absent[0],intact[0])>=-.001
    upper = min(absent[1],intact[1])>=-.001
    deployed = label(safe and primary[0]>=.001,upper and primary[1]>0)
    evidence = label(contrast[0]>=.0005 and repeat>=.05,contrast[1]>0)
    budget = 'negative'
    if work<=.20:
        budget = ('inconclusive' if exhaustive[0]<.001 else
                  label(primary[0]>=.65*exhaustive[0],half[1]>0))
    return dict(deployment=deployed,evidence=evidence,budget=budget)


def slices(gain,repeated,held):
    assert (held<=repeated).all()
    return {key:float(gain[which].mean()) for key,which in [('repeat',repeated),('held',held),
            ('familiar',repeated&~held),('other',~repeated)]}


def summary(y,cue,held,hits,records):
    draws = np.random.default_rng(5432).integers(REPORT,size=(5000,REPORT))
    repeated = cue>=0
    assert y.shape==cue.shape==(REPORT,COUNT) and repeated.sum()>=2000 and repeated.any(1).sum()>=800
    assert held.sum()>0 and (repeated&~held).sum()>0
    result = dict(repeats=int(repeated.sum()),stories=int(repeated.any(1).sum()),held=int(held.sum()))
    deltas = {}
    for name in GROUPS:
        data = records[name]
        costs,pred = data['loss'],data['top']
        base = costs[:,0]
        correct = pred[:,0]==y
        gain = base[:,None]-costs
        deltas[name] = gain
        output = dict(scan=int(data['count'].sum())*COUNT,tree=int(data['work'].sum()),
                      nodes=int(data['nodes'].sum()),max_depth=int(data['levels'].max()),
                      queries=int(np.prod(y.shape)),agreement=int((data['at'][:,0]//8==data['at'][:,1]//8).sum()),
                      error=float(data['error'].max()),guard=float(data['worst'].max()))
        assert output['guard']<=BUDGET+TOL and output['error']<=TOL
        for i,arm in enumerate(METHODS):
            g = gain[:,i]
            first = pred[:,i]==y
            details = dict(saved=confidence(g,draws),bits=float(costs[:,i].mean()),
                        first=int(first.sum()),lost=int((correct&~first).sum()),fixed=int((first&~correct).sum()),
                        harmed=int((g<0).sum()),over=int((g<-BUDGET-TOL).sum()),max=float(-g.min()),
                        stories_harmed=int((g.sum(1)<0).sum()),**slices(g,repeated,held))
            if name=='Interrupted' and i:
                good = hits[:,(i-1)%2]
                details.update(hits=int(good.sum()),held_hits=int((good&held).sum()),
                               from_hits=float((g*good).mean()))
            output[arm] = details
        result[name] = output
    a,r,c = [result[k] for k in GROUPS]
    primary = a['TreeFloor']['saved']
    g = deltas['Interrupted']
    contrast = result['paired'] = confidence(g[:,4]-deltas['Removed'][:,4],draws)
    half = result['half'] = confidence(g[:,4]-.5*g[:,3],draws)
    ratio = max(x['tree']/x['scan'] for x in (a,r,c))
    result['decision'] = decision(primary,r['TreeFloor']['saved'],c['TreeFloor']['saved'],
                    contrast,a['TreeFloor']['repeat'],ratio,a['ScanFloor']['saved'],half)
    return result


def fixtures():
    yes = [.002,.001,.003]
    no = [0.,-.001,.001]
    x = decision(yes,no,no,yes,.05,.2,yes,yes)
    assert all(y=='success' for y in x.values())
    assert decision(no,no,no,yes,.04,.21,yes,yes)==dict(deployment='negative',evidence='negative',budget='negative')
    assert decision(yes,no,no,no,.1,.18,no,yes)==dict(deployment='success',evidence='negative',budget='inconclusive')
    narrow = [.001,0.,.002]
    assert all(z=='inconclusive' for z in decision(narrow,no,no,narrow,.05,.2,narrow,no).values())
    x = np.repeat(np.arange(10),128).reshape(10,128)
    ix = np.random.default_rng(5432).integers(10,size=(40,10))
    assert confidence(x,ix)==confidence(x[:,0],ix)
    assert decision(yes,[-.001,-.002,0],no,yes,.1,.18,yes,yes)['deployment']=='inconclusive'
    return 6
