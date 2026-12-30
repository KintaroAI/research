"""F287. Score future IDs from text reconstructed from a root. No fitting."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from subword_common import HERE,bind,observations,digest,load,stream,write
from subword_dense import passage_loss,sample,text_scores,analytic
from subword_open import reader,store
import subword_repair as rates
import context_utility as utility

SPEC = HERE.parent/'tasks/00275-subword-context.json'
MODULES = ['subword_dense','subword_open','subword_repair','repair_wire',
           'context_utility','subword_context','test_subword_context','audit287']


def inputs(f257,f263,f266,f270,f280,f258):
    setup = bind(f257,SPEC,MODULES)
    assert '4090' in setup['device']
    refs,ids,_,readers = rates.sources(f257,f263,f266,f270,f280)
    setup.update({k:v for k,v in refs.items() if k.startswith('f')})
    a = load(f258/'verified.json')
    assert a==load(f258/'scores.json') and a['training']['setup']==digest(f258/'setup.json')
    assert load(f258/'setup.json')['f257']==setup['f257']
    assert a['training']['weights']==digest(f258/'terminal.pt')
    assert a['raw']==digest(f258/'predictions.npz')
    setup['f258'] = digest(f258/'verified.json')
    seq = stream(f257,'report')[np.arange(utility.N)[:,None]*768+np.arange(80)]
    np.testing.assert_array_equal(ids,seq[:,:64])
    return setup,reader('Dense',f258,None,None),seq[:,64:],utility.contexts(ids,readers)


@torch.no_grad()
def scores(model,context,targets,verify=False):
    assert context.ndim==2 and 1<=context.shape[1]<=64
    x = np.column_stack((context,targets[:,:-1])).astype('i8')
    y = torch.as_tensor(targets.astype('i8'),device='cuda')
    ids = torch.as_tensor(x,device='cuda')
    assert torch.equal(ids[:,-15:],y[:,:-1])
    predictions,costs = [],[]
    for a,b in zip(ids.split(64),y.split(64),strict=True):
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            out = model(a,select=(slice(None),slice(-16,None))).float()
        assert out.shape==(len(a),16,10000)
        predictions.append(out.argmax(-1))
        costs.append(passage_loss(out,b,verify))
    c = torch.cat(costs).cpu().numpy()
    assert np.isfinite(c).all()
    return torch.cat(predictions).cpu().numpy().astype('<u2'),c


def preflight(setup,model,targets,info,f257,f258):
    x,widths,packed = info
    for name,w in packed.items():
        assert widths[name]==w.shape[1]
    _,ids = text_scores(model,sample(f257,'report',8))
    np.testing.assert_array_equal(ids,np.load(f258/'predictions.npz')['predictions'][:8])
    assert analytic()<1.e-8
    y = targets[:64]
    given = x['Last64'][:64]
    first,c = scores(model,given,y)
    np.testing.assert_allclose(c,scores(model,given,y,True)[1],rtol=0,atol=1e-8)
    for i in range(16):
        z = y.copy()
        z[:,i:] = (z[:,i:]+1)%10000
        new,d = scores(model,given,z)
        np.testing.assert_array_equal(first[:,:i+1],new[:,:i+1])
        np.testing.assert_array_equal(c[:,:i],d[:,:i])
    # Compare target alignment with the original full output projection.
    full_context = torch.as_tensor(np.column_stack((given,y[:,:-1])).astype('i8'),device='cuda')
    with torch.no_grad(),sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        reference = model(full_context)[:,63:79].argmax(-1).cpu().numpy()
    np.testing.assert_array_equal(first,reference)
    y0 = x[utility.PRIMARY]
    assert np.array_equal(x['Swapped8tail'][:,:56],np.roll(y0[:,:56],1024,axis=0))
    for k in ['Other8tail','Swapped8tail']:
        assert np.array_equal(x[k][:,-8:],x['Last8']) and not np.array_equal(x[k],y0)
    for delta in (0.,-1.,1.):
        assert utility.gap(np.full(64,delta))['ci95']==[delta,delta]
    counts = dict(archive=10,reader=8,targets=2048,causal=16,oracle=2,donor=2,
                  pack=len(packed),paired=3)
    setup['observations'] = observations(SPEC,{k:(0,n) for k,n in counts.items()})


def main(mode,out,f257,f263,f266,f270,f280,f258):
    assert mode in ('preflight','run','verify')
    setup,model,y,info = inputs(f257,f263,f266,f270,f280,f258)
    if mode=='preflight':
        out.mkdir(exist_ok=True,parents=True)
        preflight(setup,model,y,info,f257,f258)
        return write(out/'setup.json',setup)
    old = load(out/'setup.json')
    assert old.pop('observations') and setup==old
    verify = mode=='verify'
    x,widths,packed = info
    raw = dict(tails=store(out,'tails',packed,verify))
    raw['contexts'] = store(out,'contexts',dict(target=y,**x),verify)
    pred,costs,checks = {},{},{}
    for name,rows in x.items():
        pred[name],costs[name] = scores(model,rows,y,verify)
        if verify:
            with np.load(out/'costs.npz') as prior:
                checks[name] = float(np.max(np.abs(prior[name]-costs[name])))
                assert checks[name]<1e-5
                costs[name] = prior[name]
    for key,bank in [('predictions',pred),('costs',costs)]:
        raw[key] = store(out,key,bank,verify)
    report = utility.summary(costs,pred,y,widths)
    for k,v in report['arms'].items():
        print(k,v['width'],round(v['first']['bits'],5),round(v['mean']['bits'],5))
    print(report['decision'],report['checks'],report['efficient'])
    result = dict(setup=digest(out/'setup.json'),raw=raw,**report)
    if verify:
        assert result==load(out/'scores.json')
        write(out/'agreement.json',checks)
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==9
    main(sys.argv[1],*map(Path,sys.argv[2:]))
