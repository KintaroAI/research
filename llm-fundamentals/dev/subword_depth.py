"""F279. Warm-start a fifth merge in F263 Mean and reconstruct from actual saved packets."""
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

import audit279 as metrics
from subword_codec import payload,restore
from subword_common import (HERE,Step,bind,cosine,digest,fingerprint,load,observations,
                            stream,vector,write)
from subword_tree import Tree,objective


SPEC = HERE.parent/'tasks/00267-subword-depth.json'
SEED = 2791
BATCH = 8
DEPTHS = range(6)
CHECKS = (0,500,2000,5000,10000,20000,30000,40000,50000,60000)
LIMIT = 4200


def panel(f257,split):
    n,stride = dict(validation=(64,1536),report=(512,3072))[split]
    return stream(f257,split)[np.arange(n)[:,None]*stride+np.arange(256)].astype('i8')


def schedule(n):
    draws = np.random.default_rng(SEED).integers(n-255,size=(60000,BATCH))
    return draws,cosine(60000,1000,.00015)


def sample(x,d):
    """At each shorter depth take all subtrees of two independent blocks."""
    if d>=4:
        return x
    width = len(x)//4
    return x[width*d:width*(d+1)]


def text_terms(costs):
    # The first eight blocks concatenate two rows per shorter depth in order.
    a,b,c = costs.reshape(3,-1).unbind()
    return torch.cat((a.reshape(4,-1).mean(1),torch.stack((b.mean(),c.mean()))))


class Deep(Tree):
    def __init__(self):
        super().__init__('Mean')
        self.levels = nn.Parameter(self.levels.detach()[[0,1,2,2,2]])

    def tree(self,ids):
        levels = [self.encode(ids.reshape(-1,8))]
        for d in range(1,6):
            levels.append(self.merge(levels[-1],d))
        return levels

    def sampled(self,clean):
        """Fuse the current parent with free descents from every higher root."""
        roots = clean[-1]
        edges = []
        for d in range(5,0,-1):
            down = self.expand(roots,d)
            child = sample(clean[d-1],d).detach()
            edges.append((1-F.cosine_similarity(down[:len(child)],child,dim=-1)).mean())
            roots = torch.cat((sample(clean[d-1],d-1),down),dim=0)
        return roots,torch.stack(edges[::-1])

    def objective(self,ids):
        leaves,aux = self.sampled(self.tree(ids))
        logits = self.read(leaves).flatten(0,1)
        ce = text_terms(F.cross_entropy(logits.float(),ids.flatten().repeat(3),reduction='none'))
        return ce.mean()+.5*aux.mean(),*ce.unbind(),*aux.unbind()


def fresh(f263):
    torch.manual_seed(SEED)
    prior = torch.load(f263/'Mean.pt',map_location='cpu',weights_only=True)
    model = Deep()
    prior['levels'] = prior['levels'][[0,1,2,2,2]]
    model.load_state_dict(prior)
    return model.cuda()


def damage(wire,k):
    """Modify only the bytes to be handed to a reader."""
    x = wire.reshape(len(wire),2,512)
    if k==0:
        return wire
    y = x.copy()
    slot = {1:slice(None),2:0,3:1}[k]
    y[:,slot] = np.roll(x[:,slot],len(x)//2,axis=0)
    return y.reshape(wire.shape)


@torch.no_grad()
def write_tree(model,ids):
    columns = [[] for _ in DEPTHS]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for part in torch.as_tensor(ids,device='cuda').split(BATCH):
            for dst,x in zip(columns,model.tree(part),strict=True):
                dst.append(x)
    return {f'wire{d}':payload(torch.cat(rows).cpu().numpy()) for d,rows in enumerate(columns)}


def unpack(model,packet,d):
    """The only inference input is this packet (or batch of independent packets)."""
    return model.descend(restore(packet,'cuda'),d)


@torch.no_grad()
def read_only(model,wires,ids=None,replay=False):
    """Use saved packets only. Truth is available to the reduction after full descent."""
    quick = ids is None
    n = len(wires['wire5'])
    pred = np.empty((6,2 if quick else 4,n,256),dtype='<u2')
    if not quick:
        loss = np.empty(pred.shape,dtype='f8')
    paths = {}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for d in DEPTHS:
            for k in range(pred.shape[1]):
                x = damage(wires[f'wire{d}'],k)
                outputs,costs = [],[]
                for i,packet in enumerate(np.split(x,n//BATCH)):
                    logits,edges = unpack(model,packet,d)
                    outputs.append(logits.argmax(-1).reshape(-1,256))
                    if quick:
                        continue
                    if k==0:
                        for name,v in edges.items():
                            paths.setdefault(name,[]).append(v)
                    truth = torch.as_tensor(ids[i*BATCH:(i+1)*BATCH],device='cuda').flatten()
                    z = logits.flatten(0,1).double()
                    if replay:
                        bits = z.logsumexp(-1)-z.gather(1,truth[:,None]).squeeze(1)
                    else:
                        bits = F.cross_entropy(z,truth,reduction='none')
                    costs.append(bits.reshape(-1,256)/math.log(2))
                pred[d,k] = torch.cat(outputs).cpu().numpy()
                if not quick:
                    loss[d,k] = torch.cat(costs).cpu().numpy()
    if quick:
        return pred
    down = {k:payload(torch.cat(rows).cpu().numpy()) for k,rows in paths.items()}
    return dict(ids=ids,pred=pred,loss=loss,**wires,**down)


@torch.no_grad()
def check_prior(model,f263,ids):
    """Same-card F263 comparison and a separate cross-card overlap count."""
    old = Tree('Mean')
    old.load_state_dict(torch.load(f263/'Mean.pt',map_location='cpu',weights_only=True))
    old.cuda()
    for key,x in old.state_dict().items():
        y = model.state_dict()[key]
        assert torch.equal(x,y[:3] if key=='levels' else y)
    assert torch.equal(model.levels[3:],old.levels[-1:].expand(2,-1))
    src = torch.tensor(ids,device='cuda')
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        before = old.tree(src.reshape(-1,64))
        after = model.tree(src)
        for d,x in enumerate(before):
            assert torch.equal(x,after[d])
            assert torch.equal(old.descend(x,d)[0],model.descend(after[d],d)[0])
        changed = src.clone()
        changed[:,128:] = (changed[:,128:]+1)%10000
        other = model.tree(changed)
        for a,b in zip(after[:5],other[:5],strict=True):
            x,y = [v.reshape(BATCH,2,-1) for v in (a,b)]
            assert torch.equal(x[:,0],y[:,0]) and not torch.equal(x[:,1],y[:,1])
        assert not torch.equal(after[-1],other[-1])
        src.zero_()
        for d,x in enumerate(after):
            packet = payload(x.cpu().numpy())
            assert torch.equal(restore(packet,'cuda'),x)
            logits,edges = model.descend(x,d)
            assert all(torch.equal(v.half().float(),v) for v in edges.values())
            swapped,_ = unpack(model,damage(packet,1),d)
            assert torch.equal(logits.roll(len(logits)//2,0),swapped)
            for k in (1,2,3):
                assert np.array_equal(packet,damage(damage(packet,k),k))
                assert not np.array_equal(packet,damage(packet,k))


@torch.no_grad()
def archive_check(model,ids,f263):
    # The first 64 IDs in each 256 block overlap one archived report block.
    wires = write_tree(model,ids)
    packet = wires['wire3']
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        pred = torch.cat([unpack(model,b,3)[0].argmax(-1).reshape(-1,64)
                          for b in np.split(packet,len(ids)//BATCH)])
    return metrics.archive(f263,ids[:,:64],packet[::4],pred.cpu().numpy()[::4])


@torch.no_grad()
def check_layout(model,ids):
    # Check indexing in full precision, independently descending each smaller group.
    with sdpa_kernel(SDPBackend.MATH):
        clean = model.tree(ids)
        result = model.objective(ids)
        for d,x in enumerate(clean):
            rows = slice(2*d,2*d+2) if d<4 else slice(None)
            chosen = x.view(BATCH,-1,2,256)[rows].reshape(-1,2,256)
            logits,down = model.descend(chosen,d)
            loss = F.cross_entropy(logits.flatten(0,1),ids[rows].flatten())
            torch.testing.assert_close(loss,result[d+1],rtol=.0001,atol=.0002)
            if d:
                truth = clean[d-1].view(BATCH,-1,2,256)[rows].reshape(-1,2,256)
                cost = 1-F.cosine_similarity(down[f'down{d}{d-1}'],truth,dim=-1).mean()
                torch.testing.assert_close(cost,result[6+d],rtol=.0001,atol=.0002)


def preflight(out,f257,f263,setup):
    metrics.oracle()
    val = panel(f257,'validation')[:BATCH]
    x = torch.as_tensor(val,device='cuda')
    model = fresh(f263)
    check_prior(model,f263,val)
    check_layout(model,x)
    setup['archive'] = archive_check(model,panel(f257,'report'),f263)
    assert setup['archive']['accuracy']>=.95
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        nodes = model.tree(x)
        for y in nodes:
            y.retain_grad()
        logits,_ = model.descend(nodes[-1],5)
        loss = F.cross_entropy(logits.flatten(0,1),x.flatten())
    loss.backward()
    for y in nodes:
        assert torch.isfinite(y.grad).all() and y.grad.norm()>0
    assert model.levels.grad.norm(dim=1).min()>0 and model.queries.grad.norm()>0
    # Use a new copy for graph capture after the eager derivative check.
    model = fresh(f263)
    before = vector(model)
    step = Step(model,x,objective)
    assert torch.equal(before,vector(model))
    assert step.opt.state and all(not v.any() for s in step.opt.state.values() for v in s.values())
    for rate in (0.,1e-5):
        y = step(x,torch.tensor(rate,device='cuda'))
        assert torch.isfinite(y).all() and y[1]>0
        assert torch.equal(before,vector(model))==(rate==0.)
    counts = dict(source=3,prior=4,archive=512,suffix=5,isolation=6,order=5,wire=6,loss=6,gradient=6,updates=2)
    setup['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})
    setup['initial'] = fingerprint(before.cpu().numpy())
    write(out/'setup.json',setup)
    print(setup['archive'],setup['observations'])


def train(out,model,rows,val,starts,lr,initial):
    ix,rates = [torch.as_tensor(a,device='cuda') for a in (starts,lr)]
    step = Step(model,rows[ix[0]].long(),objective)
    assert fingerprint(vector(model).cpu().numpy())==initial
    log = torch.empty((len(lr),13),device='cuda')
    history,timings,validation = {},[],{}
    reason = 'complete'
    torch.cuda.synchronize()
    start = time.monotonic()
    for i in range(len(lr)+1):
        if i:
            log[i-1].copy_(step(rows[ix[i-1]].long(),rates[i-1]))
        if i and i%100==0:
            assert torch.isfinite(log[i-100:i]).all()
        budget = False
        if i and i%1000==0:
            elapsed = time.monotonic()-start
            timings.append(elapsed)
            print(i,elapsed,'loss',log[i-100:i,0].mean().item(),flush=True)
            budget = elapsed>=LIMIT and i<len(lr)
        if i in CHECKS or budget:
            pred = validation[str(i)] = read_only(model,write_tree(model,val))
            history[str(i)] = metrics.validation(pred,val)
            print('validation',i,history[str(i)],flush=True)
            reason = metrics.stop(history,i,budget)
            if reason!='complete':
                break
    elapsed = time.monotonic()-start
    path = out/'Mean.pt'
    torch.save(model.state_dict(),path)
    trace = out/'updates.npz'
    with trace.open('xb') as f:
        np.savez(f,starts=starts[:i],rates=lr[:i],log=log[:i].cpu().numpy(),timings=timings,**validation)
    return dict(steps=i,reason=reason,seconds=elapsed,log=digest(trace),weights=digest(path),history=history)


def evaluate(out,name,model,ids,verify):
    path = out/(name+'.npz')
    if verify:
        with np.load(path) as f:
            old = dict(f)
        wires = {k:x for k,x in old.items() if k.startswith('wire')}
        raw = read_only(model,wires,ids,replay=True)
        for k,v in write_tree(model,ids).items():
            np.testing.assert_array_equal(v,wires[k])
        for key,x in raw.items():
            if key!='loss':
                np.testing.assert_array_equal(x,old[key])
        diff = float(np.max(np.abs(raw['loss']-old['loss'])))
        assert diff<=1e-5
        return old,diff
    raw = read_only(model,write_tree(model,ids),ids)
    with path.open('xb') as f:
        np.savez(f,**raw)
    return raw,None


def main(mode,out,f257,f263):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    setup = bind(f257,SPEC,['subword_tree','subword_codec','subword_depth','test_subword_depth',
                           'audit259','audit263','audit279'])
    assert '3090' in setup['device']
    meta,prior = load(f263/'setup.json'),load(f263/'verified.json')
    assert prior==load(f263/'scores.json') and digest(f263/'setup.json')==prior['setup']
    assert meta['f257']==setup['f257'] and prior['updates']['Mean']['steps']==30000
    for name,h in meta['code'].items():
        assert digest(HERE/(name+'.py'))==h
    assert digest(f263/'Mean.pt')==prior['updates']['Mean']['weights']
    assert digest(f263/'Mean.npz')==prior['updates']['Mean']['raw']
    source = stream(f257,'train')
    starts,lr = schedule(len(source))
    setup.update(f263=digest(f263/'verified.json'),starts=fingerprint(starts))
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        return preflight(out,f257,f263,setup)
    known = load(out/'setup.json')
    initial = known.pop('initial')
    assert known.pop('archive') and known.pop('observations') and setup==known
    verify = mode=='verify'
    report,val = panel(f257,'report'),panel(f257,'validation')
    model = fresh(f263)
    assert fingerprint(vector(model).cpu().numpy())==initial
    if verify:
        old = load(out/'scores.json')
        training = old['training']
        assert digest(out/'Mean.pt')==training['weights']
    else:
        assert not list(out.glob('*.pt')) and not list(out.glob('*.npz'))
        rows = torch.tensor(np.asarray(source),device='cuda',dtype=torch.int32).unfold(0,256,1)
        training = train(out,model,rows,val,starts,lr,initial)
        del rows,model
    arms,raw,errors,files = {},{},{},{}
    frequent = metrics.frequent(f257)
    for name in ('Copied','Trained'):
        if name=='Copied':
            model = fresh(f263)
        else:
            model = Deep().cuda()
            model.load_state_dict(torch.load(out/'Mean.pt',map_location='cpu',weights_only=True))
        record,errors[name] = evaluate(out,name,model,report,verify)
        files[name] = digest(out/(name+'.npz'))
        arms[name] = metrics.measure(record,frequent)
        raw[name] = record['pred'][:,0].copy()
        del model,record
        print(name,[level['clean']['acc'] for level in arms[name]['levels']])
    result = metrics.summary(raw,report,frequent[0],arms,training)
    result.update(setup=digest(out/'setup.json'),training=training,raw=files,arms=arms)
    if verify:
        assert result==old
        write(out/'agreement.json',errors)
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)
    print(result['decision'],result['checks'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    main(sys.argv[1],*map(Path,sys.argv[2:]))
