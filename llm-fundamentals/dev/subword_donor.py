"""F392. Intervene on the retrieved content before the same probability mixture."""
from pathlib import Path
import sys
import numpy as np
import torch
from subword_common import HERE,bind,digest,fingerprint,load,observations,write
from subword_countwords import store
import subword_suffix as ref
import donor_probe as task
import hedge_probe

SPEC=HERE.parent/'tasks/00380-subword-donor.json'
MODULES=ref.MODULES+['subword_countwords','hedge_probe','donor_probe','subword_donor',
                    'test_subword_donor','audit392']
eq=np.testing.assert_array_equal


def inputs(root):
    cfg=bind(root/'exp_00257/001_corpus',SPEC,MODULES)
    f=root/'exp_00258/001_dense'
    p=root/'exp_00386/001_confirm'
    q=root/'exp_00391/001_hedge'
    for n,d in [(258,f),(386,p),(391,q)]:
        r=load(d/'verified.json')
        assert r==load(d/'scores.json')
        cfg['f'+str(n)]=digest(d/'verified.json')
        if n==258:
            assert digest(d/'terminal.pt')==r['training']['weights']
            assert digest(d/'setup.json')==r['training']['setup']
        else:
            assert digest(d/'setup.json')==r['setup']
            for k,h in r['raw'].items():assert digest(d/(k+'.npz'))==h
    assert load(q/'setup.json')['f386']==cfg['f386']
    c=load(p/'setup.json')
    assert digest(p/'source.json')==c['source'] and c['f257']==cfg['f257']
    assert digest(p/'panel.npz')==load(p/'source.json')['panel']
    lm=ref.reader.reader('Dense',f,None,None).requires_grad_(False)
    cfg['reader']=ref.old.frozen((lm,))[0]
    assert cfg['reader']==c['frozen'][0]
    with np.load(p/'panel.npz') as z:
        text=z['active'][256:]
        records=np.concatenate((text[:,:64],z['fill'][256:]))
    with np.load(p/'bank.npz') as z:banks,query=z['bank'],z['query']
    order=query.ravel()
    present=np.concatenate([np.isin(a,b) for a,b in zip(query,banks,strict=True)])
    a={}
    for name,mask in [('present',present),('missing',~present)]:
        ix=np.flatnonzero(mask)
        a[name]=ix[order[ix].argsort()]
        eq(order[a[name]],np.arange(3840))
    with np.load(p/'trace.npz') as t:
        for name,kind,mode,accept in [('Tree','tree','Two','accepted'),('Rare','rare','Rare2','literal')]:
            with np.load(p/('choice-'+mode+'.npz')) as z:
                a[accept]=z['accepted']
                rank=z['rank']
            loc=t[kind].reshape(-1,4)[np.arange(len(order)),rank].reshape(query.shape)
            a[name+'Index']=np.take_along_axis(banks,loc,axis=1).ravel()
    a['SwapIndex'],a['FillIndex']=task.donors(query,banks,a['TreeIndex'],a['accepted'])
    prefixes={k:records[a[k+'Index']] for k in ('Tree','Rare','Swap','Fill')}
    prefixes['Rotate']=np.roll(prefixes['Tree'],32,axis=1)
    cfg['selection']={k:fingerprint(v) for k,v in a.items()}
    return cfg,p,q,lm,a,prefixes,text[order,160:256],text[order,256:],order


@torch.no_grad()
def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    out.mkdir(exist_ok=True,parents=True)
    cfg,p,q,lm,a,contexts,short,targets,ix=inputs(root)
    setup=out/'setup.json'
    pilot=mode=='preflight'
    if not pilot:
        recorded=load(setup)
        assert recorded.pop('observations') and recorded==cfg
    def score(past,y):return ref.story(lm,past,y)['cost']
    stop=32 if pilot else len(ix)
    s=short[:stop]
    y=targets[:stop]
    a['suffix']=score(s,y)
    with np.load(p/'references.npz') as z:eq(a['suffix'],z['suffix'][ix[:stop]])
    for name,prefix in contexts.items():
        if pilot and name not in ('Tree','Rare'):continue
        history=np.column_stack((prefix[:stop],s))
        a[name]=score(history,y)
        if name in ('Tree','Rare'):
            with np.load(p/('read-Two.npz' if name=='Tree' else 'read-Rare2.npz')) as z:
                eq(a[name],z['forced'][:stop])
        if pilot:
            changed=y.copy()
            changed[:,16:]=(y[:,16:]+1)%10000
            eq(score(history,changed)[:,:16],a[name][:,:16])
        print(name,stop,'scored',flush=True)
    with np.load(q/'386.npz') as prior:
        for policy in task.POLICIES:
            z,w=task.mix(a['suffix'],a['Tree'],a['accepted'][:stop],policy)
            eq(z,prior[policy][:stop])
            eq(w,prior['w'+policy][:stop])
    assert ref.old.frozen((lm,))[0]==cfg['reader']
    if pilot:
        task.tests()
        hedge_probe.controls()
        checks=dict(integrity=3,pairs=3840,substitute=4,prefix=3,future=stop,identity=3,thresholds=6)
        cfg['observations']=observations(SPEC,{k:(0,v) for k,v in checks.items()})
        return write(setup,cfg)
    verify=mode=='verify'
    result=task.measure(a)
    result.update(setup=digest(setup),raw={'reads':store(out,'reads',a,verify)[0]})
    if verify:assert load(out/'scores.json')==result
    write(out/('verified.json' if verify else 'scores.json'),result)
    print([result[k] for k in ['decision','missing','lexical']],flush=True)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
