"""F441. Open one group using a learned content search with no position label."""
from pathlib import Path
import sys

import numpy as np
import torch

import recsa_force as earlier
from recsa_force import dist,route,ev
import recsa_mentions as corpus
import recsa_locator as locator
from subword_common import HERE,digest,load,write,observations

SPEC = HERE.parent/'tasks/00429-recsa-locate.json'
MODULES = earlier.MODULES+['recsa_locate','recsa_mentions','recsa_locator','test_recsa_locate','audit441']
CASES = route.CASES[1:]


def verdict(gap,lead,comparisons,reference):
    def check(condition,references,goal):
        intervals = np.array([comparisons[k] for k in references])
        if not condition or min(intervals[:,0])<goal:
            return 'negative'
        return 'success' if min(intervals[:,1])>0 else 'inconclusive'
    return dict(access=check(gap>=15 and lead>=.9*reference,['Score','Shift'],10),
                learned=check(True,['Bag','Mean'],5))


def contrast(wins,baseline):
    delta = wins-baseline
    sample = np.random.default_rng(4412).choice(delta,size=(5000,len(delta)))
    return [int(delta.sum()),*np.percentile(sample.sum(1),[2.5,97.5]).tolist()]


def judge(raw,cue,chosen):
    hit = chosen//8==cue[:,None]//8
    opened = (raw['parents']==cue[:,None,None,None,None]//8).any(-1)
    wins = ev.wins(raw)
    return dict(wins=int(sum(wins)),exact=int((chosen[:,0]==cue).sum()),top=int(hit[:,0].sum()),
                eight=int(hit.any(1).sum()),exposed=int(opened.any((2,3)).sum()),
                solved_top=int((hit[:,0]*wins).sum()))


def inputs(panel,f257,source,lex,check=False):
    for name,(x,q,cue,tgt),_ in earlier.inputs(panel,f257,source):
        if name not in CASES:
            continue
        positions,views,question,borders = corpus.panel(x,q,lex,check)
        assert np.diff(borders).min()>0
        yield name,(x,q,cue,tgt),(positions,views,question,borders)


def qualify(args,keys,query,table,model,pools,old,lex):
    predictor = locator.fresh(table)
    start = predictor.project.weight.detach().clone()
    opt = torch.optim.AdamW(predictor.parameters(),lr=.0003,fused=True)
    order,rate = locator.schedule()
    assert order.shape==(8192,128) and len(rate)==8192
    np.testing.assert_allclose(rate[[0,255,-1]],[.0003/256,.0003,.00003])
    check = locator.update(predictor,opt,keys[:128],query[:128],.0003)
    assert check[1]>0 and torch.isfinite(check).all() and not torch.equal(start,predictor.project.weight)
    assert torch.equal(predictor.words[:10000],table[:10000])
    for name,(x,q,cue,tgt),(positions,views,question,borders) in inputs(*args,lex,True):
        print(name,len(positions),np.diff(borders).min(),np.diff(borders).max(),flush=True)
        scores,chosen = locator.rank(predictor,views,question,borders,lex['weights'])
        assert all(v.shape==(128,8) for v in chosen.values())
        if name=='Gap4096':
            for arm in route.ARMS:
                raw = route.evaluate(model,pools,x[:4],q[:4],cue[:4],tgt[:4],arm)
                for k in ('scores','parents'):
                    np.testing.assert_array_equal(raw[k],old[f'{name}_{arm}_{k}'][:4])
    return observations(SPEC,dict(archives=(0,3),pairs=(0,len(keys)),isolation=(0,512),
                              reader=(0,3),update=(0,1),ranking=(0,2),decision=(0,5)))


def score(args,lex,predictor,model,pools,old):
    archive,summary = {},{}
    for name,(x,q,cue,tgt),(positions,views,question,borders) in inputs(*args,lex):
        scores,picks = locator.rank(predictor,views,question,borders,lex['weights'])
        table = dict(positions=positions,views=views,query=question,borders=borders,q=q,cue=cue)
        wins = {k:ev.wins(dict(scores=old[f'{name}_{k}_scores'])) for k in ['Score','Exact']}
        results = {k:dict(wins=int(v.sum())) for k,v in wins.items()}
        for arm,idx in picks.items():
            chosen = np.where(idx<0,-1,positions[idx])
            # Only the first ranked candidate can influence the reader.
            output = route.evaluate(model,pools,x,q,chosen[:,0],tgt,'Exact')
            wins[arm] = ev.wins(output)
            results[arm] = judge(output,cue,chosen)
            print(name,arm,results[arm],flush=True)
            if arm!='Shift':
                table[arm+'_rank'] = scores[arm]
            table[arm+'_index'] = idx
            for key in ('scores','parents','coverage','work'):
                table[arm+'_'+key] = output[key]
        results['change'] = {k:contrast(wins['Learned'],v) for k,v in wins.items() if k!='Learned'}
        results['counts'] = [int(op(np.diff(borders))) for op in (min,np.median,max)]
        summary[name] = results
        archive.update({name+'_'+k:v for k,v in table.items()})
    return archive,summary


def main(mode,out,*argv):
    setup,panel,models = dist.sources(SPEC,MODULES,*argv[:-2])
    model,pools = models['Learned']
    f257,f258,f431,f438 = argv[0],argv[4],argv[-2],argv[-1]
    for name,folder in [('f431',f431),('f438',f438)]:
        record = load(folder/'verified.json')
        prev = load(folder/'setup.json')
        assert record==load(folder/'scores.json') and record['setup']==digest(folder/'setup.json')
        assert all(setup['code'][k]==v for k,v in prev['code'].items())
        setup[name] = digest(folder/'verified.json')
    assert record['raw']==digest(f438/'outputs.npz') and record['decision']=='success'
    assert load(f431/'verified.json')['raw']==digest(f431/'predictions.npz')
    args = (panel,f257,f431)
    lex = corpus.lexicon(f257)
    pairs,k,q = corpus.corpus(f257,lex)
    keys,question = [torch.as_tensor(x,dtype=torch.long,device='cuda') for x in (k,q)]
    old = dict(np.load(f438/'outputs.npz'))
    table = ev.load_reader(f258/'terminal.pt').table.weight.detach()
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        setup['observations'] = qualify(args,keys,question,table,model,pools,old,lex)
        np.savez(out/'pairs.npz',pairs=pairs,**lex)
        write(out/'setup.json',dict(setup,pairs=digest(out/'pairs.npz')))
        return
    gate = load(out/'setup.json')
    assert all(gate[k]==v for k,v in setup.items()) and all(x['value']==0 for x in gate['observations'])
    assert gate['pairs']==digest(out/'pairs.npz')
    saved = np.load(out/'pairs.npz')
    for key,value in dict(lex,pairs=pairs).items():
        np.testing.assert_array_equal(saved[key],value)
    verify = mode=='verify'
    assert verify or mode=='run'
    predictor,training = locator.fit(out,table,keys,question,verify)
    raw,summary = score(args,lex,predictor,model,pools,old)
    path = out/'outputs.npz'
    if verify:
        expected = dict(np.load(path))
        assert raw.keys()==expected.keys()
        for key,val in expected.items():
            np.testing.assert_array_equal(val,raw[key])
    else:
        np.savez(path,**raw)
    result = verdict(summary['Gap4096']['Learned']['wins'],summary['Lead4096']['Learned']['wins'],
                     summary['Gap4096']['change'],summary['Lead4096']['Score']['wins'])
    write(out/('verified.json' if verify else 'scores.json'),dict(
        summary,training=training,setup=digest(out/'setup.json'),raw=digest(path),decision=result))
    print(result)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
