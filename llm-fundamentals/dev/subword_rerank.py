"""F410. Reorder F405 half candidates without decoding an extra answer."""
from pathlib import Path
import sys

import numpy as np
import torch

import bankread_lookup as bank
import rerank_score as rule
import subword_bankread as prior
from subword_common import HERE,bind,digest,load,observations,write
from subword_open import store


SPEC = HERE.parent/'tasks/00398-subword-rerank.json'
MODULES = [*prior.MODULES,'rerank_score','subword_rerank','test_subword_rerank','audit410']
eq = np.testing.assert_array_equal


def inputs(f257,f348,f357,f367,f381,f398,f405):
    cfg,pilot,ids = prior.inputs(f257,f348,f357,f367,f381,f398)
    earlier = load(f405/'setup.json')
    assert all(earlier[k]==v for k,v in cfg.items())
    record = load(f405/'verified.json')
    assert record==load(f405/'scores.json') and record['setup']==digest(f405/'setup.json')
    assert record['decision']=='success'
    for file,h in record['raw'].items():
        assert digest(f405/file)==h
    cfg.update(bind(f257,SPEC,MODULES))
    check = earlier['qualification']['Hybrid']
    cfg.update(f405=digest(f405/'verified.json'),reader=check['reader'],tree=check['tree'])
    return cfg,pilot,ids,check


def qualify(out,cfg,pilot,tree,net,check):
    q,_ = prior.questions(pilot)
    n = len(q)
    packet,complete = prior.pilot_wire(tree,'Hybrid',pilot)
    key,query = bank.heads(tree,net,packet,q,'Hybrid')
    ranks = bank.rank(query[:,0],key,bank.WIDTHS[:-1])
    assert check['hit']==(ranks[:,-1,1]<=16).mean()
    assert check['damaged']==(ranks[:,-1,2]<=16).mean()
    short,_,winners = rule.candidates(net,packet,query,key)
    eq(winners['Sum1'],ranks[:,-1,0])
    for j,k in enumerate(rule.BUDGETS):
        valid = (short[:,:k]==np.arange(n)[:,None]//4).any(1)
        eq(valid,ranks[:,-1,1]<=k)
    for label,win in winners.items():
        loc,words,_ = bank.open_path(tree,net,packet,'Hybrid',win,query)
        eq(loc//4,win)
        eq(complete[loc],words)
    old,answer,_ = bank.open_path(tree,net,packet,'Hybrid',ranks[:,-1,0],query)
    loc,words,_ = bank.open_path(tree,net,packet,'Hybrid',winners['Sum1'],query)
    eq(loc,old)
    eq(words,answer)
    rule.shifts(n)
    z = torch.zeros(32,128)
    pos,values = rule.shortlist(torch.ones(32,4),torch.ones(128,4),128)
    assert (pos==torch.arange(128)).all()
    for pick in rule.decide(pos,values,z).values():
        assert not pick.any()
    assert prior.frozen(tree,net)==(cfg['tree'],cfg['reader'])
    counts = dict(sources=7,pilot=len(pilot),report=8192,prior=n,damage=n,one=n,
                  read=n*len(winners),project=n*16,ties=2)
    cfg.update(qualification=check,observations=observations(SPEC,{k:(0,v) for k,v in counts.items()}))
    write(out/'setup.json',cfg)
    print('F410 qualified',n,counts,'matched',check,flush=True)


def score(out,ids,tree,net,f398,f405,verify):
    q,a = prior.questions(ids)
    unique = bank.classes(q)[1]==1
    n = len(q)
    at = np.arange(n)
    packet = np.fromfile(f398/'Hybrid.bin',dtype='u1').reshape(-1,192)
    with np.load(f398/'Hybrid-audit.npz') as full:
        decoded = prior.questions(full['pred'])[1]
    key,query = bank.heads(tree,net,packet,q,'Hybrid')
    earlier = load(f405/'verified.json')
    with np.load(f405/'Hybrid.npz') as prev:
        eq(key.cpu().numpy(),prev['key'])
        eq(query[:,0].contiguous().cpu().numpy(),prev['query'])
        ranks = prev['ranks'][:,-1]
        base_address = prev['ChosenAddress']
        base_words = prev['ChosenWords']
        given = prev['GivenHalfAddress']
        given_words = prev['GivenHalfWords']
    short,children,winners = rule.candidates(net,packet,query,key)
    eq(winners['Sum1'],ranks[:,0])
    raw = dict(shortlist=short,children=children.cpu().numpy(),query=query[:,1].contiguous().cpu().numpy())
    given_joint = (given==at)&(given_words==a).all(1)
    ceilings = {}
    for k in rule.BUDGETS:
        possible = ranks[:,1]<=k
        eq(possible,(short[:,:k]==at[:,None]//4).any(1))
        ceilings[str(k)] = dict(halves=int(possible.sum()),joint=int((possible&given_joint).sum()))
    rows,hits,changes = {},{},{}
    for tag in rule.LABELS:
        chosen = winners[tag]
        loc,words,log = bank.open_path(tree,net,packet,'Hybrid',chosen,query)
        eq(loc//4,chosen)
        eq(decoded[loc],words)
        if tag=='Sum1':
            eq(loc,base_address)
            eq(words,base_words)
        raw.update({tag+'Address':loc,tag+'Words':words,tag+'Scores':log})
        row,joint = bank.measure(loc,words,q,a,unique)
        if tag=='Sum1':
            assert row==earlier['rows']['HybridChosen']
        row['half'] = int((chosen==at//4).sum())
        rows[tag] = row
        correct = loc==at
        hits[tag] = np.column_stack([correct,joint])
        changes[tag] = dict(place=rule.changes(hits['Sum1'][:,0],correct),
                            joint=rule.changes(hits['Sum1'][:,1],joint))
        print(tag,row,changes[tag],flush=True)
    signature = store(out,'results',raw,verify)
    return dict(raw=signature,rows=rows,changes=changes,ceilings=ceilings,queries=n,unique=int(unique.sum()),
                literal=earlier['rows']['Literal'],**rule.outcome(hits))


@torch.no_grad()
def run(mode,out,*folders):
    torch.set_float32_matmul_precision('highest')
    cfg,pilot,ids,check = inputs(*folders)
    tree,net,_ = prior.models('Hybrid',*folders[2:6])
    assert prior.frozen(tree,net)==(cfg['tree'],cfg['reader'])
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        return qualify(out,cfg,pilot,tree,net,check)
    verify = mode=='verify'
    if not verify:
        assert {f.name for f in out.iterdir()}=={'setup.json'}
    setup = load(out/'setup.json')
    assert setup.pop('qualification')==check and setup.pop('observations') and cfg==setup
    summary = score(out,ids,tree,net,*folders[-2:],verify)
    assert prior.frozen(tree,net)==(cfg['tree'],cfg['reader'])
    result = dict(setup=digest(out/'setup.json'),**summary)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('F410',result['decision'],result['checks'],result['paired'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==10 and sys.argv[1] in ('preflight','run','verify')
    run(sys.argv[1],*map(Path,sys.argv[2:]))
