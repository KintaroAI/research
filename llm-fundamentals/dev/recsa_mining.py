"""F520. Does an extra mined negative improve retrieval under interruption?"""
from pathlib import Path
import sys
import time
import numpy as np
import torch

import recsa_distractors as train
import recsa_hitcheck as evaluation
import recsa_locator as locator
from subword_common import HERE,bind,digest,load,write,observations

SPEC = HERE.parent/'tasks/00508-recsa-mining.json'
MODULES = ['recsa_locator','recsa_mentions','recsa_index','recsa_partition','recsa_transfer',
           'recsa_interrupt','recsa_hitcheck','recsa_distractors','recsa_mining',
           'test_recsa_mining','audit520','audit444']


def archives(f257,cache,f228,f242,f441,f452,f514):
    setup = bind(f257,SPEC,MODULES)
    info = load(f257/'setup.json')
    assert info['manifest']==digest(cache/'manifest.json')
    manifest = load(cache/'manifest.json')
    assert all(manifest[k]==v for k,v in info['inputs'].items())
    assert set(manifest['shards'])=={f'data{i:02d}.json' for i in [0,49,*range(2,24)]}
    setup['manifest'] = info['manifest']
    docs = []
    for name,folder in [('f228',f228),('f242',f242),('f441',f441),('f452',f452),('f514',f514)]:
        prev = load(folder/'setup.json')
        ref = load(folder/'verified.json')
        assert ref['setup']==digest(folder/'setup.json')
        setup[name] = digest(folder/'verified.json')
        if name in ('f228','f242'):
            docs.extend(prev['rows'])
        else:
            assert ref==load(folder/'scores.json') and prev['f257']==setup['f257']
            assert all(prev['code'][k]==v for k,v in setup['code'].items() if k in prev['code'])
            if name=='f441':
                assert prev['pairs']==digest(folder/'pairs.npz')
                assert ref['training']['weights'][-1]==digest(folder/'lookup-8192.pt')
            else:
                assert ref['raw']==digest(folder/'outputs.npz')
                parent = 'f441' if name=='f452' else 'f452'
                assert prev[parent]==setup[parent]
    assert len(docs)==512 and len(set(r['doc'] for r in docs))==512
    assert set(r['shard'] for r in docs)=={f'data{i}.json' for i in range(24,30)}
    return setup


def save(path,values,verify):
    if verify:
        with np.load(path) as old:
            assert set(old.files)==set(values)
            for key,v in values.items():
                np.testing.assert_array_equal(v,old[key])
    else:
        assert not path.exists()
        np.savez(path,**values)
    return digest(path)


def main(mode,out,f257,cache,f228,f242,f441,f452,f514):
    assert mode in ('preflight','run','verify')
    pilot,verify = mode=='preflight',mode=='verify'
    setup = archives(f257,cache,f228,f242,f441,f452,f514)
    with np.load(f441/'pairs.npz') as stored:
        lex = dict(stored)
    views,metadata = train.sources(f257,lex)
    setup['offsets'] = dict(positive=[int(lex['pairs'].min()),int(lex['pairs'].max())],
                            negative=[int(metadata['offset'].min()),int(metadata['offset'].max())])
    print('source checks',setup['offsets'],flush=True)
    out.mkdir(exist_ok=True,parents=True)
    if not pilot:
        old = load(out/'setup.json')
        assert all(old[k]==v for k,v in setup.items()) and all(v['value']==0 for v in old['observations'])
    base = train.embed(f441)
    validation = locator.validate(base,*[torch.as_tensor(x,device='cuda',dtype=torch.long) for x in views[:2]])
    assert validation==load(f441/'verified.json')['training']['validation'][-1]
    inputs,fields = evaluation.stories(f452,f514,f257,lex)
    panels = dict(Base=evaluation.rank(base,*inputs))
    evaluation.reference(f452,panels['Base'],fields)
    print('Base and F452 agree',validation,flush=True)
    start = time.perf_counter()
    mining = train.mine(base,views,metadata,pilot)
    seconds = time.perf_counter()-start
    stats = train.stats(mining)
    print('mining',stats,round(seconds,2),flush=True)
    if pilot:
        steps = {label:train.fit(out,f441,label,views,mining,mode) for label in train.ARMS}
        assert steps['Hard'][0]>steps['Random'][0]
        setup.update(mining=stats,steps=steps,validation=validation)
        setup['observations'] = observations(SPEC,dict(archives=(0,4),support=(0,len(lex['pairs'])),
                 visible=(0,len(fields['cue'])),reference=(0,len(fields['cue'])),
                 mining=(0,mining['order'].size),decisions=(0,evaluation.checks())))
        write(out/'setup.json',setup)
        return
    if verify:
        seconds = load(out/'scores.json')['mining_seconds']
    mined = save(out/'mining.npz',mining,verify)
    training = {}
    for label in train.ARMS:
        model,log = train.fit(out,f441,label,views,mining,mode)
        training[label] = log
        panels[label] = evaluation.rank(model,*inputs)
    scores = evaluation.summarize(panels,fields)
    print(scores,flush=True)
    raw = dict(fields)
    for label,row in panels.items():
        raw.update({label+'_'+k:v for k,v in row.items()})
    scores.update(setup=digest(out/'setup.json'),raw=save(out/'outputs.npz',raw,verify),
                  training=training,mining=stats,mined=mined,mining_seconds=seconds)
    if verify:
        assert scores==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),scores)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
