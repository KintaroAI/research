"""F300. Read the transfer from four children of a single F263 passage packet."""
from pathlib import Path
import sys

import numpy as np
import torch

from subword_common import HERE,bind,digest,load,observations,write
import subword_open as reader
from subword_roleprobe import MODULES
import unfold_role as role

SPEC = HERE.parent/'tasks/00288-subword-unfold.json'


def inputs(f257,f263,f285,f297):
    cfg = bind(f257,SPEC,[*MODULES,'unfold_role','subword_unfold','audit300','test_subword_unfold'])
    assert '4090' in cfg['device']
    for n,path,files in [(263,f263,()),(285,f285,('panel','keys-F263','read-F263')),
                         (297,f297,('fit','keys-F263','scores-F263'))]:
        s = load(path/'verified.json')
        assert s==load(path/'scores.json') and s['setup']==digest(path/'setup.json')
        assert load(path/'setup.json')['f257']==cfg['f257']
        if n==263:
            assert s['updates']['Mean']['weights']==digest(f263/'Mean.pt')
        for name in files:
            assert s['raw'][name]==digest(path/(name+'.npz'))
        cfg['f'+str(n)] = digest(path/'verified.json')
    a = dict(np.load(f285/'panel.npz'))
    keys = dict(np.load(f285/'keys-F263.npz'))
    fit = dict(np.load(f297/'fit.npz'))
    bank = dict(np.load(f297/'keys-F263.npz'))
    ref = np.load(f297/'scores-F263.npz')['credit'][0]
    return cfg,a,keys,fit,bank,ref,s['weights']['F263']['held']


@torch.no_grad()
def capture(model,a,keys,f285):
    p = a['p'].copy()
    original,internal = reader.send(model,p,16)
    # The 64-ID batch groups 128 children together. F285's event
    # keys used 32-row calls, so store the children with that geometry.
    stored = reader.send(model,p.reshape(-1,16),16)[0]
    x,y = (role.vectors(b) for b in (stored,internal))
    c = np.sum(x*y,axis=1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
    print('16-ID vs 64-ID batching',int(np.any(stored!=internal,axis=1).sum()),c.min(),c.mean())
    np.testing.assert_array_equal(keys['p'],original)
    p.fill(0)
    # Only the saved bytes reach the expansion and the retyped passage.
    expanded,read = reader.receive(model,keys['p'],16,3)
    np.testing.assert_array_equal(read,np.load(f285/'read-F263.npz')['p'])
    retyped = reader.send(model,read.reshape(-1,16),16)[0]
    event = stored.reshape(-1,4,1024)[np.arange(len(p)),a['positions']]
    np.testing.assert_array_equal(event[a['pi']],keys['e'][a['ei']])
    return dict(Stored=stored,Expanded=expanded,Retyped=retyped,decoded=read)


def main(mode,out,f257,f263,f285,f297):
    assert mode in ('preflight','run','verify')
    cfg,a,keys,fit,bank,ref,hashes = inputs(f257,f263,f285,f297)
    model = reader.reader('Mean',None,f263,None).requires_grad_(False)
    wire = capture(model,a,keys,f285)
    if mode=='preflight':
        from test_subword_unfold import control
        control()
        out.mkdir(exist_ok=True,parents=True)
        donor = np.roll(keys['p'][:32],16,axis=0)
        changed = reader.receive(model,donor,16,3)[0].reshape(32,4,1024)
        np.testing.assert_array_equal(changed,np.roll(wire['Expanded'][:128].reshape(32,4,1024),16,axis=0))
        assert (a['positions'][a['pi']]==a['cells'][:,4,None]).all()
        role.predict(a,keys,fit,bank,ref,hashes,wire,control=True)
        counts = dict(archive=4,identity=len(a['p']),folds=8,untouched=len(a['pi']),order=2,
                      erased=32,negative=2,positions=4)
        cfg.update(observations=observations(SPEC,{k:(0,v) for k,v in counts.items()}))
        return write(out/'setup.json',cfg)
    baseline = load(out/'setup.json')
    assert baseline.pop('observations') and baseline==cfg
    verify = mode=='verify'
    diffs,votes = role.predict(a,keys,fit,bank,ref,hashes,wire)
    files = {k:reader.store(out,k,v,verify) for k,v in [('wire',wire),('margins',diffs),('votes',votes)]}
    s = dict(setup=digest(out/'setup.json'),raw=files,fidelity=role.fidelity(a,wire),**role.summarize(votes))
    if verify:
        assert s==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),s)
    print(s['decision'],{k:v['estimate'] for k,v in s['scores'].items()})


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    main(sys.argv[1],*map(Path,sys.argv[2:]))
