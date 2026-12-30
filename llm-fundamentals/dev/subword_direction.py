"""F344. Use the original passages and fixed predictor output for a reversed request."""
from pathlib import Path
import sys
import numpy as np
import torch

import subword_twinloss as ref
import subword_sibling as base
import sibling_probe as probe
from subword_countwords import store
from subword_common import HERE,load,bind,digest,write,observations
import direction_probe as test

SPEC=HERE.parent/'tasks/00332-subword-direction.json'
MODULES=ref.MODULES+['subword_direction','test_subword_direction','audit344','direction_probe']
ARMS=('Mixed','Paired','Sibling','Copy')


@torch.no_grad()
def swap(p,k,ids,old):
    m=ref.earlier(p,k if k in ('Sibling','Copy') else 'Start')
    if k in ('Mixed','Paired'):
        m.load_state_dict(torch.load(p[332]/(k+'.pt'),weights_only=True,map_location='cpu'))
    before=base.state(m)
    def packet(tree):
        w=base.reader.send(tree,ids.reshape(-1,16),16)[0]
        return base.gpu(base.values(w))
    x=packet(m.tree)
    predicted=m.predict(x)
    bank=ref.net.targets(packet(m.teacher))
    np.testing.assert_array_equal(predicted.cpu().numpy(),old['pred'],strict=True)
    np.testing.assert_array_equal(bank.cpu().numpy(),old['other'],strict=True)
    order=torch.arange(len(x),device=x.device)^1
    assert torch.equal(x[order][order],x)
    assert torch.equal(m.key(x[order])[order],m.key(x))
    reverse=m.predict(x[order])[order]
    assert torch.equal(bank,ref.net.targets(packet(m.teacher))) and base.state(m)==before
    return reverse.cpu().numpy()


def inputs(root):
    p={**ref.paths(root),332:root/'exp_00332/001_align'}
    cfg=bind(p[257],SPEC,MODULES)
    assert '3090' in cfg['device']
    scores={}
    for i in (327,332):
        s=scores[i]=load(p[i]/'verified.json')
        assert s==load(p[i]/'scores.json') and digest(p[i]/'setup.json')==s['setup']
        assert cfg['f257']==load(p[i]/'setup.json')['f257']
        cfg['f'+str(i)]=digest(p[i]/'verified.json')
    assert cfg['f327']==load(p[332]/'setup.json')['f327']
    pieces=[bytes.fromhex(x) for x in load(p[257]/'pieces.json')]
    ids=base.panel(p[257],'report')
    keep=np.array([b'\n\n' not in b''.join(map(pieces.__getitem__,row)) for row in ids])
    assert keep.sum()>=1000
    cfg['kept']=int(keep.sum())
    for k in ARMS:
        n=327 if k in ('Sibling','Copy') else 332
        assert digest(p[n]/(k+'.pt'))==scores[n]['training'][k]['weights']
        assert digest(p[332]/(k+'.npz'))==scores[332]['raw'][k]
    return cfg,p,ids,keep,scores[332]


def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    out.mkdir(exist_ok=True,parents=True)
    cfg,p,ids,keep,s=inputs(root)
    print('Intact windows',cfg['kept'])
    test.controls()
    setup=out/'setup.json'
    if mode!='preflight':
        prior=load(setup)
        assert prior.pop('observations') and prior==cfg
    table,raw={},{}
    for k in ARMS:
        with np.load(p[332]/(k+'.npz')) as old:
            np.testing.assert_array_equal(ids,old['ids'])
            pred,bank=old['pred'],old['other']
            reverse=swap(p,k,ids,old)
            hits=probe.neighbor_hits(pred,bank)
            assert probe.estimate(hits)==s['views'][k]['forecast']
            print(k,'original',hits.mean())
            if mode=='preflight':continue
            table[k]=test.score(pred,reverse,bank)
            raw[k]=store(out,k,dict(keep=keep,reverse=reverse,**table[k]),mode=='verify')[0]
    if mode=='preflight':
        cfg['observations']=observations(SPEC,{k:(0,v) for k,v in dict(source=3,passages=int(keep.sum()),
             original=4,swap=8192,ties=4,decisions=5).items()})
        return write(setup,cfg)
    r=dict(setup=digest(setup),raw=raw,**test.report(table,keep))
    print(r['decision'],{k:v['balanced']['estimate'] for k,v in r['views'].items()})
    if mode=='verify':assert r==load(out/'scores.json')
    write(out/('verified.json' if mode=='verify' else 'scores.json'),r)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
