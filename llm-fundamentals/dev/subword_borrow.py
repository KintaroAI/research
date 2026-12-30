"""F317. Apply prerecursion edit vectors to three frozen recursive readers."""
from pathlib import Path
import sys

import numpy as np
import torch

import edit_panel as panel
import edit_scores as scores
import subword_edits as original
from subword_common import HERE,bind,digest,load,observations,write
from subword_integrity import store
from subword_tree import Tree

SPEC = HERE.parent/'tasks/00305-subword-borrow.json'
MODULES = [*original.MODULES,'subword_integrity','subword_borrow','audit317','test_subword_borrow']
READERS = ('F259Mean','F263Mean','Uniform','Freeze')
METHODS = ('Direct','Unrelated','Inverse')


def inputs(f257,f259,f263,f288,f296):
    cfg = bind(f257,SPEC,MODULES)
    assert '3090' in cfg['device'] and original.continuous.BATCH==256
    for n,folder in [(259,f259),(263,f263),(288,f288),(296,f296)]:
        record,link = load(folder/'verified.json'),load(folder/'setup.json')
        assert record==load(folder/'scores.json') and record['setup']==digest(folder/'setup.json')
        for k in ('f257','f259','f263'):
            if k in cfg:
                assert cfg[k]==link[k]
        for key,value in link['code'].items():
            if key in cfg['code']:
                assert cfg['code'][key]==value
        cfg['f'+str(n)] = digest(folder/'verified.json')
        if n==288:
            assert link['device']==cfg['device']
            for k in ('panel','F259Mean','F263Mean'):
                assert digest(f288/(k+'.npz'))==record['raw'][k]
            cfg['overlap'] = record['overlap']
        else:
            for k in (('Uniform','Freeze') if n==296 else ('Mean',)):
                item = record['updates'][k]
                assert digest(folder/(k+'.pt'))==item['weights']
                assert digest(folder/(k+'.npz'))==item['raw']
    ref,test = panel.panel(f257)
    with np.load(f288/'panel.npz') as a:
        for k,v in dict(ref=ref,test=test,labels=panel.IX).items():
            np.testing.assert_array_equal(v,a[k])
    return cfg,ref,test


def instance(name,f259,f263,f296):
    if name in READERS[:2]:
        m,_,archive = original.load_reader(name,f259,f263,None)
    else:
        m = Tree('Mean')
        m.load_state_dict(torch.load(f296/(name+'.pt'),map_location='cpu',weights_only=True))
        m.requires_grad_(False).eval().cuda()
        archive = f296/(name+'.npz')
    assert not m.training and not any(p.requires_grad for p in m.parameters())
    return m,archive


def verdict(eligible,absolute,comparisons):
    if not eligible:
        return 'inconclusive'
    ok = all(comparisons[k]['estimate']>=.25 and comparisons[k]['ci95'][0]>0
             for k in ('Plain','Unrelated','Inverse'))
    return 'success' if ok and absolute>=.75 and comparisons['own']['ci95'][0]>-.05 else 'negative'


def check():
    tests = {k:dict(estimate=.25,ci95=[.01,.5]) for k in ('Plain','Unrelated','Inverse','own')}
    assert verdict(False,.80,tests)=='inconclusive'
    assert verdict(True,.75,tests)=='success'
    assert verdict(True,.74,tests)=='negative'
    tests['own']['ci95'][0] = -.05
    assert verdict(True,.75,tests)=='negative'


def preflight(cfg,ref,test,f259,f263,f288,f296):
    check()
    scores.controls(ref,test)
    cfg.update(archive={},baseline={})
    for k in READERS:
        m,path = instance(k,f259,f263,f296)
        cfg['archive'][k] = original.archive(m,None,path)
        wire,pred = original.checked_reader(m,None,np.concatenate([ref,test]))
        cfg['baseline'][k] = original.qualification(ref,test,*np.split(pred,2))
        if k in READERS[:2]:
            with np.load(f288/(k+'.npz')) as a:
                np.testing.assert_array_equal(a['source'],wire)
                np.testing.assert_array_equal(np.vstack((a['reference'],a['Plain'])),pred)
        else:
            assert cfg['archive'][k]['agreement']>=.99
        ops = panel.directions(panel.values(wire[:panel.N],None))
        assert np.isfinite(ops['Direct']).all() and not np.array_equal(ops['Direct'],ops['Unrelated'])
        print(k,cfg['archive'][k],cfg['baseline'][k]['qualified'])
    n = dict(prior=5,panel=5120,archive=4,known=4,eligible=4,reversal=40,decision=4)
    cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in n.items()})


def borrow(old,current):
    x = panel.values(current,None)
    directions = panel.directions(panel.values(old,None))
    return {k:panel.project(x+directions[k].reshape(40,2,256).repeat(64,axis=0),None)
            for k in METHODS}


def alignment(one,two):
    a,b = (x.reshape(40,512) for x in (one,two))
    d = np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    assert d.min()>0
    return float(np.mean((a*b).sum(1)/d))


def transfer(out,name,model,ref,test,arms,replay):
    with np.load(out/'F259Mean.npz') as a,np.load(out/(name+'.npz')) as b:
        old,previous = np.split(a['source'],2)
        current = b['Plain_wire']
        own = b['Direct']
        cosine = alignment(a['delta'],b['delta'])
        plain = b['Plain']
    wire = borrow(old,current)
    raw = {k+'_wire':v for k,v in wire.items()}
    for k in METHODS:
        raw[k] = original.read(model,wire[k],None)
    raw['legacy'] = original.read(model,previous,None)
    h = store(out,name+'-borrow',raw,replay)
    summaries = {k:scores.word_change(ref,test,raw[k],plain,k) for k in METHODS}
    exact = lambda x:(x==test[panel.REVERSE]).all(1).astype('f8')
    actual = exact(raw['Direct'])
    gaps = {k:scores.interval(actual-exact(v)) for k,v in
            dict(Plain=plain,own=own,Unrelated=raw['Unrelated'],Inverse=raw['Inverse']).items()}
    eligible = arms['F259Mean']['direct_pass'] and arms[name]['direct_pass']
    return dict(scores=summaries,delta=gaps,alignment=cosine,
                legacy=scores.baseline(test,raw['legacy']),
                decision=verdict(eligible,actual.mean(),gaps)),h


def main(mode,out,f257,f259,f263,f288,f296):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    cfg,ref,test = inputs(f257,f259,f263,f288,f296)
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        preflight(cfg,ref,test,f259,f263,f288,f296)
        return write(out/'setup.json',cfg)
    setup = load(out/'setup.json')
    assert cfg=={k:v for k,v in setup.items() if k not in ('archive','baseline','observations')}
    replay = mode=='verify'
    fields = dict(ref=ref,test=test,labels=panel.IX)
    hashes = {'panel':store(out,'panel',fields,replay)}
    own,other = {},{}
    for k in READERS:
        model,path = instance(k,f259,f263,f296)
        assert setup['archive'][k]==original.archive(model,None,path)
        own[k],hashes[k] = original.execute(out,k,model,None,ref,test,setup,replay)
        if k in READERS[:2]:
            assert own[k]==load(f288/'verified.json')['arms'][k]
            with np.load(out/(k+'.npz')) as a,np.load(f288/(k+'.npz')) as b:
                assert set(a)==set(b)
                for key in a:
                    np.testing.assert_array_equal(a[key],b[key])
        if k!='F259Mean':
            other[k],hashes[k+'-borrow'] = transfer(out,k,model,ref,test,own,replay)
            direct = other[k]['scores']['Direct']['exact']['estimate']
            print(k,'local',own[k]['direct_pass'],'borrowed',direct,other[k]['decision'])
    results = dict(raw=hashes,setup=digest(out/'setup.json'),arms=own,transfer=other,
                   decision=other['Uniform']['decision'],overlap=cfg['overlap'])
    if replay:
        assert results==load(out/'scores.json')
        write(out/'verified.json',results)
    else:
        write(out/'scores.json',results)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    main(sys.argv[1],*map(Path,sys.argv[2:]))
