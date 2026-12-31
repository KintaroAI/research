"""F526. Can a precomputed passage prior recover F522's reranking gain?"""
from pathlib import Path
import sys
import numpy as np
import torch

import audit522
import recsa_hitcheck as replay
import recsa_index as tree
import recsa_keyscore as training
import recsa_priorrank as metrics
import recsa_rerank as prior
from recsa_jointdata import TRAIN
from recsa_mining import save
from subword_common import HERE,digest,load,observations,write

SPEC = HERE.parent/'tasks/00514-recsa-keyprior.json'
MODULES = ['recsa_keyprior','recsa_keyscore','recsa_priorrank','test_recsa_keyprior','audit526']


def sources(f257,cache,f228,f242,f441,f452,f514,f520,f522):
    setup = prior.setup_for(f257,cache,f228,f242,f441,f452,f514,f520)
    old = load(f522/'setup.json')
    assert all(old[k]==v for k,v in setup.items())
    summary = load(f522/'verified.json')
    assert summary==load(f522/'scores.json') and summary['setup']==digest(f522/'setup.json')
    assert summary['raw']==digest(f522/'outputs.npz') and summary['lists']==digest(f522/'lists.npz')
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    setup.update(f522=digest(f522/'verified.json'),joint_spec=setup['spec_sha256'],spec_sha256=digest(SPEC))
    setup['code'].update({m:digest(HERE/(m+'.py')) for m in MODULES})
    return setup,summary


def score(model,lists,keys,lex,old,f520):
    # For diagnostics, weight every training-list slot equally, including reused keys.
    view = lists['key'][:TRAIN]
    train_score = training.encode(model,view).cpu().numpy()
    train_bins = metrics.feature(view,lex)
    means = metrics.means(train_bins,train_score)
    # Only this forward pass writes the extra deployed scalar for each open candidate.
    bank = training.encode(model,keys).cpu().numpy()
    bins = metrics.feature(keys,lex)
    simple = means[bins]
    raw = {k:old[k] for k in ('positions','cue','borders','oracle','swap')}
    raw.update(train_score=train_score,train_feature=train_bins,means=means,feature=bins,bank=bank)
    report = {}
    with np.load(f520/'outputs.npz') as prev:
        for label in ('Hard','Base'):
            for method in ('Group','Scan','Full'):
                name = label+method
                if method=='Full':
                    logits = prev[label+'_remote'].astype(float)/.07
                    ranks = metrics.full(old['borders'],logits,bank,simple)
                    np.testing.assert_array_equal(ranks[0],old[label+'Scan_ids'])
                    joint = None
                else:
                    ids = old[name+'_ids']
                    logits = old[name+'_original']
                    ranks = metrics.fixed(ids,logits,bank,simple)
                    np.testing.assert_array_equal(ranks[0],ids)
                    loc = (logits+old[name+'_joint']).argmax(1)
                    joint = ids[np.arange(len(loc)),loc]
                raw[name] = ranks
                report[name] = metrics.describe(ranks,old,joint)
                print(name,'hits',[report[name][a]['hits'] for a in metrics.ARMS],report[name]['change'],flush=True)
    primary = report['HardGroup']
    assert primary['Original']['hits']==126 and primary['joint']==150
    outcome = metrics.decision(primary['change']['Original'])
    return raw,dict(summary=report,decision=outcome,bins=metrics.report_bins(train_bins,means,raw))


def main(mode,out,f257,cache,f228,f242,f441,f452,f514,f520,f522):
    assert mode in ('preflight','run','verify')
    torch.cuda.set_per_process_memory_fraction(.43)
    pilot,verify = mode=='preflight',mode=='verify'
    setup,source = sources(f257,cache,f228,f242,f441,f452,f514,f520,f522)
    if pilot:
        audit522.training(f522,source,f257,f441)
        audit522.recount(f522,source,f520)
    else:
        saved = load(out/'setup.json')
        assert all(saved[k]==v for k,v in setup.items()) and all(x['value']==0 for x in saved['observations'])
    lex = dict(np.load(f441/'pairs.npz'))
    with np.load(f522/'lists.npz') as z:
        lists = {k:z[k] for k in ('key','cos','order','slot')}
    old = dict(np.load(f522/'outputs.npz'))
    for label in ('HardGroup','HardScan','BaseGroup','BaseScan'):
        assert np.all(np.diff(old[label+'_original'],axis=1)<=0)
    (keys,_,_),target = replay.stories(f452,f514,f257,lex)
    for key,v in target.items():
        np.testing.assert_array_equal(v,old[key])
    base = tree.embed(f441)
    table = base.words.clone()
    base.load_state_dict(torch.load(f520/'Hard-2048.pt',map_location='cpu',weights_only=True))
    assert torch.equal(base.words,table)
    out.mkdir(parents=True,exist_ok=True)
    if pilot:
        setup['pilot'] = training.fit(mode,out,base,lists,source)
        setup['observations'] = observations(SPEC,dict(archives=(0,6),lists=(0,len(lists['key'])),
                     visible=(0,len(target['cue'])),zero=(0,32),key=(0,256),decisions=(0,metrics.checks(lex))))
        write(out/'setup.json',setup)
        print('F526 setup passed',setup['pilot'])
        return
    model,info = training.fit(mode,out,base,lists,source)
    raw,result = score(model,lists,keys,lex,old,f520)
    result.update(setup=digest(out/'setup.json'),raw=save(out/'outputs.npz',raw,verify),training=info)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('F526',result['decision'])


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
