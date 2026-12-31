"""F522. Correct eight-way locator rankings without injecting missing sources."""
from pathlib import Path
import sys
import numpy as np
import torch
import recsa_index as tree
import recsa_joint as joint
import recsa_jointdata as data
import recsa_mining as mining
from subword_common import HERE,digest,load,write,observations

SPEC = HERE.parent/'tasks/00510-recsa-rerank.json'
MODULES = ['recsa_rerank','recsa_joint','recsa_jointdata','test_recsa_rerank','audit522']


def contrast(joint,other,swap):
    diff = joint.astype(int)-other.astype(int)
    left = np.arange(len(swap))<swap
    pairs = (diff+diff[swap])[left]
    assert diff.sum()==pairs.sum()
    sample = np.random.default_rng(5222).choice(pairs,size=(5000,len(pairs)))
    return [int(diff.sum()),*np.percentile(sample.sum(1),[2.5,97.5]).tolist()]


def decision(prior,displaced):
    if prior[0]<10 or displaced[0]<5:
        return 'negative'
    return 'success' if min(prior[1],displaced[1])>0 else 'inconclusive'


def stats(positions,cue,oracle,swap,logits):
    z = logits['original']
    assert (z.argmax(1)==0).all()
    available = positions//8==cue[:,None]//8
    covered = available.any(1)
    results = dict(available=int(covered.sum()),missing=int((~covered).sum()))
    good = {}
    for v in ('original','joint','displaced'):
        s = z if v=='original' else z+logits[v]
        selected = positions[np.arange(len(cue)),s.argmax(1)]
        ok = selected//8==cue//8
        good[v] = ok
        assert not (ok&~covered).any()
        results[v] = dict(hits=int(ok.sum()),exact=int((selected==cue).sum()),
                          oracle=int((ok&oracle).sum()),recovered=int((ok&~good['original']).sum()),
                          lost=int((~ok&good['original']).sum()),wrong_on_present=int((covered&~ok).sum()))
    results['gains'] = {v:contrast(good['joint'],good[v],swap) for v in ('original','displaced')}
    return results


def checks():
    assert decision([10,1,11],[5,.5,10])=='success'
    assert decision([10,1,11],[5,0,10])=='inconclusive'
    assert decision([9,1,11],[5,2,10])=='negative'
    assert decision([10,1,11],[4,2,10])=='negative'
    swap = np.array([1,0,3,2])
    assert contrast(np.ones(4),np.zeros(4),swap)==[4,4.,4.]
    z = np.tile([1.,0.],(4,1))
    pos = np.array([[8,16],[16,8],[23,17],[25,8]])
    m = stats(pos,np.full(4,8),np.ones(4,bool),swap,
              dict(original=z,joint=z*-2,displaced=z*0))
    assert m['joint']==dict(hits=2,exact=2,oracle=2,recovered=2,lost=1,wrong_on_present=1)
    assert m['missing']==1
    return 6


def setup_for(f257,cache,f228,f242,f441,f452,f514,f520):
    setup = mining.archives(f257,cache,f228,f242,f441,f452,f514)
    saved = load(f520/'setup.json')
    assert all(saved[k]==v for k,v in setup.items())
    prior = load(f520/'verified.json')
    assert prior==load(f520/'scores.json') and prior['decision']=='success'
    assert prior['setup']==digest(f520/'setup.json') and prior['raw']==digest(f520/'outputs.npz')
    assert prior['training']['Hard']['weights'][-1]==digest(f520/'Hard-2048.pt')
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    setup.update(f520=digest(f520/'verified.json'),origin_spec=setup['spec_sha256'],spec_sha256=digest(SPEC))
    setup['code'].update({m:digest(HERE/(m+'.py')) for m in MODULES})
    return setup


def main(mode,out,f257,cache,f228,f242,f441,f452,f514,f520):
    assert mode in ('preflight','run','verify')
    pilot,verify = mode=='preflight',mode=='verify'
    setup = setup_for(f257,cache,f228,f242,f441,f452,f514,f520)
    out.mkdir(parents=True,exist_ok=True)
    if not pilot:
        saved = load(out/'setup.json')
        assert all(saved[k]==v for k,v in setup.items()) and all(v['value']==0 for v in saved['observations'])
    lex = dict(np.load(f441/'pairs.npz'))
    model = tree.embed(f441)
    table = model.words.clone()
    model.load_state_dict(torch.load(f520/'Hard-2048.pt',map_location='cpu',weights_only=True))
    assert torch.equal(model.words,table)
    lists = data.lists(f257,lex,model)
    if pilot:
        inputs,target = data.open_lists(f452,f514,f257,f520,lex)
        setup['pilot'] = joint.fit(mode,out,model,lists)
        setup['offsets'] = [int(lists['pairs'].min()),int(lists['pairs'].max())]
        setup['observations'] = observations(SPEC,dict(archives=(0,5),sources=(0,data.TOTAL),
                coverage=(0,len(target['cue'])),visible=(0,len(target['cue'])),
                mining=(0,data.VALID),correction=(0,32),decisions=(0,checks())))
        write(out/'setup.json',setup)
        print('F522 setup passed',setup['pilot'])
        return
    train = mining.save(out/'lists.npz',lists,verify)
    correction,training = joint.fit(mode,out,model,lists)
    inputs,target = data.open_lists(f452,f514,f257,f520,lex)
    scores = {}
    raw = dict(target)
    for label,x in inputs.items():
        logged = joint.score(correction,x,target['swap'])
        pos = target['positions'][target[label+'_ids']]
        scores[label] = stats(pos,target['cue'],target['oracle'],target['swap'],logged)
        raw.update({label+'_'+k:v for k,v in logged.items()})
        print(label,scores[label],flush=True)
    diffs = scores['HardGroup']['gains']
    result = dict(setup=digest(out/'setup.json'),training=training,lists=train,
                  raw=mining.save(out/'outputs.npz',raw,verify),summary=scores,
                  decision=decision(diffs['original'],diffs['displaced']))
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('F522',result['decision'])


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
