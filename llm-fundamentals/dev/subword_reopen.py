"""F294. Route from serialized F279 coarse messages before opening any fine packets."""
from pathlib import Path
import math
import sys

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend

import subword_depth as depth
import subword_reopen_score as scoring
from repair_wire import pack14,take14
from subword_common import HERE,bind,digest,load,observations,write
from subword_reopen_view import page

SPEC = HERE.parent/'tasks/00282-subword-reopen.json'
MODULES = ['subword_codec','subword_tree','subword_depth','test_subword_depth','audit259',
           'audit263','audit279','repair_wire','subword_reopen','subword_reopen_score',
           'subword_reopen_view','audit294','test_subword_reopen']


def inputs(f257,f263,f279):
    cfg = bind(f257,SPEC,MODULES)
    assert '3090' in cfg['device']
    for key,folder in [('f263',f263),('f279',f279)]:
        s = load(folder/'verified.json')
        assert s==load(folder/'scores.json') and s['setup']==digest(folder/'setup.json')
        meta = load(folder/'setup.json')
        assert cfg['f257']==meta['f257']
        cfg[key] = digest(folder/'verified.json')
    assert meta['f263']==cfg['f263'] and meta['device']==cfg['device']
    for k,v in meta['code'].items():
        assert cfg['code'][k]==v
    assert digest(f263/'Mean.pt')==load(f263/'verified.json')['updates']['Mean']['weights']
    assert digest(f279/'Mean.pt')==s['training']['weights']
    assert digest(f279/'Trained.npz')==s['raw']['Trained']
    assert max(load(f279/'agreement.json').values())<=1e-5
    cfg['steps'] = s['training']['steps']
    return cfg


def uncertainty(logits,alternate=False):
    z = logits.double()
    if alternate:
        logp = z.log_softmax(-1)
        return logp.amax(-1).exp(),-(logp.exp()*logp).sum(-1)/math.log(2)
    u = z-z.amax(-1,keepdim=True)
    p = u.exp()
    mass = p.sum(-1)
    moment = (p*u).sum(-1)
    return 1/mass,(mass.log()-moment/mass)/math.log(2),mass,moment


@torch.no_grad()
def read(model,wire,d,check=False):
    """Only fixed model, held bytes and depth. Keep the exact F279 batch sizes."""
    width = 8<<d
    batch = depth.BATCH*(256//width)
    assert len(wire)%batch==0 and wire.shape==(len(wire),1024) and wire.dtype==np.uint8
    predictions,parts,errors = [],[],[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for chunk in np.split(wire,len(wire)//batch):
            logits = depth.unpack(model,chunk,d)[0]
            predictions.append(logits.argmax(-1).reshape(-1,width))
            if d>=4:
                z = uncertainty(logits)
                parts.append(torch.stack(z).reshape(4,-1,256))
                if check:
                    other = uncertainty(logits,True)
                    errors.append(torch.stack([(a-b).abs().amax() for a,b in zip(z[:2],other,strict=True)]))
    pred = torch.cat(predictions).cpu().numpy().astype('<u2')
    if d<4:
        return pred
    fields = torch.cat(parts,dim=1).cpu().numpy()
    assert np.isfinite(fields).all()
    gap = torch.stack(errors).amax(0).cpu().tolist() if errors else []
    assert not gap or max(gap)<=1.e-9
    return pred.reshape(-1,256),fields,gap


def decide(model,wire,d,check):
    pred,fields,gap = read(model,wire,d,check)
    scores = scoring.priorities(fields[0],fields[1])
    order = np.argsort(-scores,axis=-1,kind='stable').astype('u1')
    return pred,fields,scores,order,gap


def fetch(model,wire,order):
    """Real k-th purchase. Decode before fetching the next layer of detail."""
    blocks = wire.reshape(len(order),4,1024)
    return np.stack([read(model,blocks[np.arange(len(order)),which],3) for which in order.T],axis=1)


def physical(out,filename,array,mode):
    if mode=='preflight':
        return array.copy()
    path = out/filename
    if mode=='run':
        with path.open('xb') as f:
            array.tofile(f)
    packets = np.fromfile(path,dtype=array.dtype).reshape(array.shape)
    np.testing.assert_array_equal(packets,array)
    return packets


def access(mode,out,f279):
    """Plans are committed before wire3 and before loading IDs or reference decisions."""
    model = depth.Deep()
    model.load_state_dict(torch.load(f279/'Mean.pt',map_location='cpu',weights_only=True))
    model = model.eval().requires_grad_(False).cuda()
    check = mode!='run'
    n = 32 if mode=='preflight' else 512
    trace,agreement = {},{}
    with np.load(f279/'Trained.npz') as saved:
        def bank(d):
            x = saved['wire'+str(d)][:n*(32>>d)]
            return physical(out,f'packets{8<<d}.bin',x,mode)
        for label,d in [('Root',5),('Halves',4)]:
            wire = bank(d)
            p,fields,scores,order,errors = decide(model,wire,d,check)
            trace[str(8<<d)] = p
            for suffix,value in zip(('Top','Entropy','Mass','Moment'),fields,strict=True):
                trace[label+suffix] = value
            trace[label+'Scores'] = scores
            trace[label+'Order'] = order
            agreement[label] = errors
            if mode=='preflight':
                wire.fill(0)
                np.testing.assert_array_equal(scoring.priorities(*fields[:2]),scores)
        detail = bank(3)
        for label,(_,limit) in scoring.STARTS.items():
            for rule,rank in zip(('Prob','Ent'),trace[label+'Order'],strict=True):
                trace[label+rule+'Reads'] = fetch(model,detail,rank[:,:limit])
        trace['DonorReads'] = fetch(model,np.roll(detail,len(detail)//2,axis=0),trace['RootOrder'][0])
        # Exhaustive reference paths, including unused siblings. No route uses them.
        trace['64'] = read(model,detail,3).reshape(n,256)
        trace['32'] = read(model,bank(2),2).reshape(n,256)
        pred = saved['pred']
        for d in (2,3,4,5):
            np.testing.assert_array_equal(trace[str(8<<d)],pred[d,0,:n])
        group = trace['64'].reshape(n,4,64)
        for label,(_,limit) in scoring.STARTS.items():
            for rule,rank in zip(('Prob','Ent'),trace[label+'Order'],strict=True):
                expected = group[np.arange(n)[:,None],rank[:,:limit]]
                np.testing.assert_array_equal(trace[label+rule+'Reads'],expected)
        swapped = np.roll(group,n//2,axis=0)[np.arange(n)[:,None],trace['RootOrder'][0]]
        np.testing.assert_array_equal(trace['DonorReads'],swapped)
    return trace,agreement


def source(mode,out,f257,f279,trace):
    ids = depth.panel(f257,'report')
    raw = physical(out,'source16.bin',ids.astype('<u2'),mode)
    tight = np.array([np.frombuffer(pack14(row),dtype='u1') for row in ids])
    tight = physical(out,'source14.bin',tight,mode)
    assert tight.shape==(512,448)
    np.testing.assert_array_equal(ids,[take14(bytes(a),256) for a in tight])
    with np.load(f279/'Trained.npz') as saved:
        np.testing.assert_array_equal(raw,saved['ids'])
        loss = saved['loss']
        for label,d in [('Root',5),('Halves',4)]:
            y = trace[str(8<<d)]
            correct = y==ids[:len(y)]
            best = -np.log2(trace[label+'Top'])
            gap = loss[d,0,:len(y)]-best
            assert gap.min()>=-1e-5 and abs(gap[correct]).max()<=1e-5
    return raw


def main(mode,out,f257,f263,f279):
    assert mode in ('preflight','run','verify')
    cfg = inputs(f257,f263,f279)
    out.mkdir(parents=True,exist_ok=True)
    if mode!='preflight':
        old = load(out/'setup.json')
        assert old.pop('observations') and old==cfg
    trace,agreement = access(mode,out,f279)
    ids = source(mode,out,f257,f279,trace)
    if mode=='preflight':
        from test_subword_reopen import controls
        controls()
        n = dict(prior=3,replay=4,isolation=2,donor=4,policy=4,probability=2,coverage=5,exact=512)
        cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in n.items()})
        return write(out/'setup.json',cfg)
    verify = mode=='verify'
    path = out/'trace.npz'
    if verify:
        with np.load(path) as prior:
            assert set(prior)==set(trace)
            for k,v in trace.items():
                np.testing.assert_array_equal(prior[k],v)
    else:
        with path.open('xb') as f:
            np.savez(f,**trace)
    result = scoring.summarize(trace,ids)
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    view = out/'reopen-v1.html'
    html = page(trace,ids,pieces,result)
    if verify:
        assert view.read_text()==html
    else:
        with view.open('x',encoding='utf-8') as f:
            f.write(html)
    files = [view,path,*sorted(out.glob('*.bin'))]
    result.update(setup=digest(out/'setup.json'),raw={p.name:digest(p) for p in files})
    print(result['decision'],result['checks'])
    if verify:
        assert result==load(out/'scores.json')
        write(out/'agreement.json',agreement)
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==6
    main(sys.argv[1],*map(Path,sys.argv[2:]))
