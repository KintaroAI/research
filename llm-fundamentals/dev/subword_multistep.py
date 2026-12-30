"""F335. Teach the existing free descents to match the original packets on longer paths."""
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

import audit279 as scores
import subword_depth as depth
import subword_deepcopy as previous
from subword_common import HERE,Step,bind,digest,fingerprint,load,observations,vector,write
from subword_tree import objective


SPEC = HERE.parent/'tasks/00323-subword-multistep.json'
MODULES = [*previous.MODULES,'subword_multistep','audit335','test_subword_multistep']
TOL = dict(rtol=1e-4,atol=.0002)


def residual(x,truth):
    return (1-F.cosine_similarity(x,truth.detach(),dim=-1)).mean()


def errors(clean,expand):
    """One descent per starting depth. Each group keeps its original row range."""
    roots = clean[-1]
    paths = {}
    for d in range(5,0,-1):
        down = expand(roots,d)
        offset = 0
        for start in range(d,6):
            target = depth.sample(clean[d-1],start)
            count = len(target)
            paths[start,d-1] = residual(down[offset:offset+count],target)
            offset += count
        assert offset==len(down)
        roots = torch.cat((depth.sample(clean[d-1],d-1),down))
    return roots,paths


def distances(paths):
    # Mean error at each of five path lengths. Keep these unweighted in the step log.
    return torch.stack([torch.stack([paths[k,k-gap] for k in range(gap,6)]).mean()
                        for gap in range(1,6)])


def loss(ce,terms,share=.5):
    far = (4*terms[1]+3*terms[2]+2*terms[3]+terms[4])/10
    return ce.mean()+.5*((1-share)*terms[0]+share*far)


class Multi(depth.Deep):
    """Every inference method is inherited. Only training targets differ."""

    def objective(self,ids):
        leaves,paths = errors(self.tree(ids),self.expand)
        logits = self.read(leaves).flatten(0,1)
        ce = depth.text_terms(F.cross_entropy(logits.float(),ids.flatten().repeat(3),reduction='none'))
        terms = distances(paths)
        return loss(ce,terms),*ce.unbind(),*terms.unbind()


def fresh(prior):
    base = depth.fresh(prior)
    model = Multi()
    model.load_state_dict(base.state_dict())
    return model.cuda()


def reference(record):
    for item in record['training'].values():
        assert item['reason']=='complete' and item['steps']==60000
    assert record['decision']!='inconclusive'
    rates = {k:record['arms'][k]['levels'][5]['clean']['acc'] for k in previous.FITS}
    return 'Random' if rates['Random']>rates['Plain'] else 'Plain'


def inputs(f257,f279,f314,f324):
    old,rows,rates = previous.inputs(f257,f279,f314)
    cfg = bind(f257,SPEC,MODULES)
    s = load(f324/'setup.json')
    assert all(s[k]==v for k,v in old.items())
    r = load(f324/'verified.json')
    assert r==load(f324/'scores.json') and r['setup']==digest(f324/'setup.json')
    name = reference(r)
    for k in (name,'Start'):
        assert r['raw'][k]==digest(f324/(k+'.npz'))
    train = r['training'][name]
    assert digest(f324/name/'Mean.pt')==train['weights']
    assert digest(f324/name/'updates.npz')==train['log']
    with np.load(f324/name/'updates.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['starts'],np.arange(480000).reshape(-1,8))
        np.testing.assert_array_equal(z['rates'],rates)
    cfg.update({k:s[k] for k in ('f279','f314','starts','rates','initial','draws','archive')})
    cfg.update(reference=name,f324=digest(f324/'verified.json'),share=.5)
    return cfg,rows[name],rates,r


@torch.no_grad()
def check_alignment(model,ids):
    """Compare every term with independent paths on the actual first batch."""
    with sdpa_kernel(SDPBackend.MATH):
        clean = model.tree(ids)
        leaves,terms = errors(clean,model.expand)
        old_leaves,old_direct = model.sampled(clean)
        assert torch.equal(old_leaves,leaves)
        direct = torch.stack([terms[k,k-1] for k in range(1,6)])
        torch.testing.assert_close(direct,old_direct,rtol=0,atol=0)
        old = depth.Deep.objective(model,ids)
        now = model.objective(ids)
        torch.testing.assert_close(torch.stack(old[1:7]),torch.stack(now[1:7]),rtol=0,atol=0)
        ce,aux = torch.stack(now[1:7]),torch.stack(now[7:])
        torch.testing.assert_close(loss(ce,aux,0.),old[0],**TOL)
        delta = {}
        for d,packets in enumerate(clean):
            take = slice(2*d,2*d+2) if d<4 else slice(None)
            starts = packets.reshape(8,-1,2,256)[take].reshape(-1,2,256)
            logits,generated = model.descend(starts,d)
            control = F.cross_entropy(logits.flatten(0,1),ids[take].flatten())
            torch.testing.assert_close(ce[d],control,**TOL)
            for j in range(d):
                target = clean[j].reshape(8,-1,2,256)[take].reshape(-1,2,256)
                pred = generated['down'+str(d)+str(j)]
                value = 1-F.cosine_similarity(pred,target,dim=-1).mean()
                torch.testing.assert_close(terms[d,j],value,**TOL)
                delta[str(d)+str(j)] = abs((terms[d,j]-value).item())
        assert len(delta)==15
    return delta


def check_gradients(model,ids):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        clean = model.tree(ids)
        for x in clean:
            x.retain_grad()
        _,paths = model.descend(clean[-1],5)
        pred = paths['down50']
        pred.retain_grad()
        target = clean[0].detach().requires_grad_(True)
        cost = residual(pred,target)
        wrong = residual(pred,target.reshape(-1,2,2,256).flip(1).reshape_as(target))
    assert abs(cost.item()-wrong.item())>1e-6
    cost.backward()
    assert target.grad is None
    for x in [pred,*clean]:
        assert torch.isfinite(x.grad).all() and x.grad.norm()>0
    assert model.levels.grad.norm(dim=1).min()>0 and model.queries.grad.norm()>0
    return [cost.item(),wrong.item()]


def qualify(out,prior,f257,f324,report,cfg,rows,old):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        previous.qualify(folder,prior,f257,report,{})
        earlier = load(folder/'setup.json')
    assert earlier['initial']==cfg['initial'] and earlier['archive']==cfg['archive']
    counts = {z['group']:z['count'] for z in earlier['observations']}
    assert all(z['value']==0 for z in earlier['observations'])
    model = fresh(prior)
    device = torch.as_tensor(rows[:8],dtype=torch.long,device='cuda')
    delta = check_alignment(model,device)
    wrong = check_gradients(model,device)
    model = fresh(prior)
    before = vector(model)
    step = Step(model,device,objective)
    assert fingerprint(before.cpu().numpy())==cfg['initial'] and torch.equal(vector(model),before)
    assert step.opt.state and all(not v.any() for s in step.opt.state.values() for v in s.values())
    for rate in (0.,1e-5):
        log = step(device,torch.tensor(rate,device='cuda'))
        assert log.shape==(13,) and torch.isfinite(log).all() and log[1]>0
        assert torch.equal(vector(model),before)==(rate==0.)
    del model,step
    name = cfg['reference']
    model = fresh(prior)
    model.load_state_dict(torch.load(f324/name/'Mean.pt',weights_only=True,map_location='cpu'))
    record,diff = depth.evaluate(f324,name,model,report,True)
    assert scores.measure(record,scores.frequent(f257))==old['arms'][name]
    counts.update(paths=len(delta),reference=len(report),detachment=1,weighting=1)
    cfg.update(observations=observations(SPEC,{k:(0,n) for k,n in counts.items()}),
               checks=dict(delta=delta,original_and_swapped=wrong,bits_error=diff))
    write(out/'setup.json',cfg)
    print('Control',name,'checks',cfg['checks'],'counts',counts)


def differences(ids,before,after):
    change = {}
    for d,w in enumerate(scores.SIZES):
        a,b = [(x[d]==ids).reshape(len(ids),-1,w) for x in (after,before)]
        change['token'+str(w)] = a.mean((1,2))-b.mean((1,2))
        change['exact'+str(w)] = a.all(2).mean(1)-b.all(2).mean(1)
        change['whole'+str(w)] = a.all((1,2))*1.-b.all((1,2))
    return scores.intervals(change)


def compare(out,f257,f324,report,old,name,record,training):
    answers = {}
    for k in ('Start',name):
        with np.load(f324/(k+'.npz'),allow_pickle=False) as src:
            np.testing.assert_array_equal(report,src['ids'])
            answers[k] = src['pred'][:,0].copy()
    common = scores.frequent(f257)
    detail = scores.measure(record,common)
    after = record['pred'][:,0]
    paired = differences(report,answers[name],after)
    verdict,checks = previous.decision(paired,detail['levels'],dict(Multi=training))
    baseline = scores.summary(dict(Copied=answers['Start'],Trained=after),report,common[0],
                              dict(Copied=old['arms']['Start'],Trained=detail),training)
    return dict(setup=digest(out/'setup.json'),training=training,arms={name:old['arms'][name], 'Multi':detail},
                raw=digest(out/'Multi.npz'),reference=name,paired=paired,benchmark=baseline,
                decision=verdict,checks=checks)


def run(mode,out,f257,f279,f314,f324,prior):
    torch.set_float32_matmul_precision('highest')
    cfg,rows,rates,old = inputs(f257,f279,f314,f324)
    name = cfg['reference']
    val,report = [depth.panel(f257,k) for k in ('validation','report')]
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        return qualify(out,prior,f257,f324,report,cfg,rows,old)
    known = load(out/'setup.json')
    assert known.pop('checks') and known.pop('observations') and known==cfg
    verify = mode=='verify'
    if verify:
        first = load(out/'scores.json')
        train = first['training']
    else:
        assert not any((out/f).exists() for f in ('Multi.npz','updates.npz','Mean.pt','scores.json'))
        prepared = torch.as_tensor(rows,device='cuda',dtype=torch.int32)
        assert fingerprint(prepared.cpu().numpy().astype('<u2'))==cfg['draws']['rows'][name]
        idx = np.arange(len(prepared)).reshape(-1,8)
        print('Multistep on',name,'rows',len(prepared),flush=True)
        train = depth.train(out,fresh(prior),prepared,val,idx,rates,cfg['initial'])
        del prepared
    assert train['history']['0']==old['training'][name]['history']['0']
    print(train['steps'],train['reason'],train['seconds'],flush=True)
    assert train['weights']==digest(out/'Mean.pt') and train['log']==digest(out/'updates.npz')
    model = fresh(prior)
    model.load_state_dict(torch.load(out/'Mean.pt',map_location='cpu',weights_only=True))
    with np.load(out/'updates.npz',allow_pickle=False) as z:
        actual = depth.read_only(model,depth.write_tree(model,val))
        np.testing.assert_array_equal(actual,z[str(train['steps'])])
    record,diff = depth.evaluate(out,'Multi',model,report,verify)
    result = compare(out,f257,f324,report,old,name,record,train)
    if verify:
        assert first==result
        write(out/'agreement.json',dict(bits_error=diff))
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)
    print('Readback',[(q['clean']['acc'],q['clean']['exact'],q['clean']['block'])
                      for q in result['arms']['Multi']['levels']])
    print(result['decision'],result['checks'],result['paired']['token256'])


def main(mode,out,f257,f279,f314,f324):
    assert mode in ('preflight','run','verify')
    with tempfile.TemporaryDirectory() as folder:
        prior = Path(folder)
        for suffix in ('.pt','.npz'):
            (prior/('Mean'+suffix)).symlink_to((f314/('Eight'+suffix)).resolve())
        run(mode,out,f257,f279,f314,f324,prior)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    main(sys.argv[1],*map(Path,sys.argv[2:]))
