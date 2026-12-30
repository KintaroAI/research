"""F438. Distinguish reaching a clue from being able to use it."""
from pathlib import Path
import sys
import torch
import numpy as np
import recsa_distance as dist
import recsa_access as route
from subword_common import HERE,digest,load,write,observations

SPEC = HERE.parent/'tasks/00426-recsa-force.json'
MODULES = dist.MODULES+['recsa_access','recsa_force','test_recsa_force','audit438']
ev = dist.ev


def paired(x,y):
    diff = ev.wins(x)-ev.wins(y)
    draws = np.random.default_rng(4381).choice(diff,(5000,len(diff)))
    return [int(diff.sum()),*np.percentile(draws.sum(1),[2.5,97.5]).tolist()]


def stats(row):
    a,b,c,d = row['scores'].reshape(-1,4).T
    opened = (row['parents']==row['cue'][:,None,None,None,None]//8).any(-1)
    return dict(wins=int(ev.wins(row).sum()),exposed=int(opened.any((2,3)).sum()),
                heads=int(opened.sum()),mean=float(row['mass'].mean()),
                strongest=float(row['mass'].max((2,3)).mean()),median=float(np.median((a-b+d-c)/2)))


def judge(gap,lead):
    diffs = [gap['vsScore'],gap['vsSham']]
    if (gap['Exact']['wins']<32 or 5*lead['Exact']['wins']<4*lead['Score']['wins']
            or min(x[0] for x in diffs)<10):
        return 'negative'
    return 'success' if min(x[1] for x in diffs)>0 else 'inconclusive'


def inputs(panel,f257,source):
    data = dist.prompt.make(panel,f257)
    old = dict(np.load(source/'predictions.npz'))
    for k in ['tgt','chosen','cue','q','sentence','insert']:
        np.testing.assert_array_equal(data[k],old[k])
    for label in route.CASES:
        n = 1024 if label=='Base' else int(label.lstrip('LeadGp'))
        x,q,cue = dist.prompt.extend(data,n,label.startswith('Gap'))
        assert np.array_equal(cue,old[label+'_Learned_cue']) and np.array_equal(q,old[label+'_Learned_q'])
        assert (cue<q).all() and ((cue^32)<q).all()
        assert ((cue^32)//64==cue//64).all() and ((cue^32)//8!=cue//8).all()
        assert np.array_equal((x[:,0]!=x[:,1]).argmax(1),cue)
        yield label,(x,q,cue,data['tgt']),dict(scores=old[label+'_Learned_scores'])


def unforced():
    torch.manual_seed(4381)
    q,k,v = torch.randn(3,2,1,1024,64,device='cuda')
    keys,values,_ = route.core.build(k,v,None,8,8)
    rot = route.bench.rotations(1024,'cuda')
    pos = torch.tensor([800,920],device='cuda')
    sub = q[torch.arange(2),:,pos].unsqueeze(2)
    dummy = pos-70
    y,opened,_,cover,work = route.read(sub,keys,values,rot,pos,dummy,'Score')
    selected = opened[:,0,0]*8
    for name,addr in [('Exact',selected),('Sham',selected^32)]:
        a,b,_,c,d = route.read(sub,keys,values,rot,pos,addr,name)
        assert all(torch.equal(x,z) for x,z in zip((y,opened,cover,work),(a,b,c,d)))


def qualify(panel,f257,source,model,pools):
    unforced()
    changed = {}
    for key,args,old in inputs(panel,f257,source):
        raw = route.evaluate(model,pools,*args,'Score',True)
        changed[key] = int((ev.wins(raw)!=ev.wins(old)).sum())
        print(key,'changed',changed[key])
        assert changed[key]<=2
        for arm in ('Exact','Sham'):
            partial = route.evaluate(model,pools,*(a[:4] for a in args),arm,True)
            np.testing.assert_array_equal(partial['work'],raw['work'][:4])
    return dict(changed=changed,observations=observations(SPEC,dict(
        source=(0,2),addresses=(0,640),replay=(0,640),forced=(0,3),causal=(0,3),decision=(0,5))))


def main(mode,out,*args):
    setup,panel,models = dist.sources(SPEC,MODULES,*args[:-1])
    model,pools = models['Learned']
    f257,source = args[0],args[-1]
    out.mkdir(exist_ok=True,parents=True)
    info = load(source/'verified.json')
    assert info==load(source/'scores.json') and info['setup']==digest(source/'setup.json')
    assert info['raw']==digest(source/'predictions.npz')
    prev = load(source/'setup.json')
    assert all(setup['code'][k]==v for k,v in prev['code'].items())
    setup['f431'] = digest(source/'verified.json')
    if mode=='preflight':
        setup.update(qualify(panel,f257,source,model,pools))
        write(out/'setup.json',setup)
        return
    gate = load(out/'setup.json')
    assert all(gate[k]==v for k,v in setup.items()) and all(r['value']==0 for r in gate['observations'])
    assert mode in ('run','verify')
    scores = dict(setup=digest(out/'setup.json'))
    archive = {}
    for key,values,old in inputs(panel,f257,source):
        raw = {}
        for arm in route.ARMS:
            raw[arm] = r = route.evaluate(model,pools,*values,arm)
            if arm=='Score':
                assert int((ev.wins(r)!=ev.wins(old)).sum())==gate['changed'][key]
            np.testing.assert_array_equal(r['work'],raw['Score']['work'])
            archive.update({f'{key}_{arm}_{k}':v for k,v in r.items()})
            print(key,arm,stats(r),flush=True)
        scores[key] = {k:stats(v) for k,v in raw.items()}
        for k in ['Score','Sham']:
            scores[key]['vs'+k] = paired(raw['Exact'],raw[k])
    path = out/'outputs.npz'
    if mode=='run':
        np.savez(path,**archive)
    else:
        old = dict(np.load(path))
        assert old.keys()==archive.keys()
        for k in old:
            np.testing.assert_array_equal(old[k],archive[k])
    scores.update(raw=digest(path),decision=judge(scores['Gap4096'],scores['Lead4096']))
    write(out/('verified.json' if mode=='verify' else 'scores.json'),scores)
    print(scores['decision'])


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
