"""F534. Repeated ordinary words across interruptions with a fixed, causal reader."""
from pathlib import Path
import sys
import numpy as np
import torch

import recsa_eval as ev
import recsa_wordbank as bank
import recsa_wordpanel as data
import recsa_wordcheck as check
import recsa_wordtrain as train
import recsa_wordsearch as search
import recsa_wordread as read
import recsa_wordmetrics as metrics
from recsa_mining import save
from subword_common import HERE,bind,digest,load,write,observations,stream,vector

SPEC = HERE.parent/'tasks/00522-recsa-words.json'
MODULES = [*data.SOURCE_MODULES,'recsa_words','recsa_wordcheck','recsa_wordtrain','recsa_wordsearch',
           'recsa_wordread','recsa_wordmetrics','audit534','test_recsa_words','recsa_locator',
           'recsa_index','recsa_mining','recsa_distractors','recsa_transferage','recsa_deliver',
           'recsa_bands','recsa_clock','recsa_eval']


def inputs(out,root,cache):
    f257 = bank.path(root,257)
    setup = bind(f257,SPEC,MODULES)
    info = load(f257/'setup.json')
    assert info['manifest']==digest(cache/'manifest.json')
    manifest = load(cache/'manifest.json')
    assert all(manifest[k]==v for k,v in info['inputs'].items())
    assert set(manifest['shards'])=={f'data{i:02d}.json' for i in [0,49,*range(2,24)]}
    setup['manifest'] = info['manifest']
    for n in (330,358,435,441,520):
        folder = bank.path(root,n)
        cfg = load(folder/'setup.json')
        ref = load(folder/'verified.json')
        assert cfg['f257']==setup['f257'] and ref['setup']==digest(folder/'setup.json')
        assert ref==load(folder/'scores.json')
        setup[f'f{n}'] = digest(folder/'verified.json')
        for module,h in cfg['code'].items():
            assert digest(HERE/(module+'.py'))==h
            setup['code'][module] = h
        if n==358:
            assert digest(folder/'source.json')==cfg['source']
            assert digest(folder/'panel.npz')==load(folder/'source.json')['panel']
        elif n==435:
            assert digest(folder/'DenseLong-16384.pt')==ref['DenseLong']['states'][-1]
        elif n==441:
            assert digest(folder/'lookup-8192.pt')==ref['training']['weights'][-1]
            assert digest(folder/'pairs.npz')==cfg['pairs']
        elif n==520:
            assert cfg['f441']==setup['f441']
            assert digest(folder/'Hard-2048.pt')==ref['training']['Hard']['weights'][-1]
            assert cfg['offsets']['positive'][1]+24<135_000_000
            lo,hi = cfg['offsets']['negative']
            assert lo-24>295_000_000 and hi+24<bank.DECOY[0]
    setup['source'] = digest(out/'source.json')
    info = load(out/'source.json')
    assert all(info[k]==v for k,v in data.spec(root).items())
    for k,h in info['files'].items():
        assert digest(out/k)==h
    for k,h in info['shards'].items():
        assert digest(data.BASE/k)==h
    return setup


def qualification(out,root,cfg,d,extra,panel,lex,text,w,models,verify):
    check.check(out,root,lex,d,panel,text)
    name,reader = models
    cfg['validation'] = train.replay(name,root,text)
    print('F520 validation',cfg['validation'],flush=True)
    ids = panel['ids'][data.PILOT]
    search.lexical_check(search.visible(ids[:5],lex),w)
    sample = train.mine(name,d,extra,True)
    steps = {arm:train.fit('preflight',out,root,d,extra,sample,arm) for arm in train.ARMS}
    assert steps['Hard']['update'][0]>steps['Random']['update'][0]
    assert steps['Hard']['validation']==steps['Random']['validation']
    cfg.update(mining=train.stats(sample,text,d),steps=steps)
    print('pilot mining',cfg['mining'],'updates',steps,flush=True)
    choices = read.actions(len(ids),panel['cue'][data.PILOT])
    forecasts = read.predict(reader,ids,choices)
    altered = ids.copy()
    altered[:,-1] = 819
    again = read.predict(reader,altered,choices)
    for k,v in forecasts.items():
        bank.EQ(v,again[k])
    cfg['pilot'] = save(out/'pilot.npz',forecasts,verify)
    cfg['oracle'],passed = read.qualify(read.costs(forecasts,panel['target'][data.PILOT]))
    print('oracle benefits in bits, overall and by role',cfg['oracle'],'passed',passed,flush=True)
    cfg['observations'] = observations(SPEC,dict(archives=(0,6),identities=(0,192),stories=(0,768),
         training=(0,len(d['pairs'])),visible=(0,1152),oracle=(int(not passed),len(ids)),
         model=(0,128),thresholds=(0,metrics.fixtures())))
    return passed


def measure(out,group,panel,lex,w,reader,models,verify):
    has_source = group in ('Transfer','Familiar')
    sl = data.TRANSFER if group=='Absent' else data.SL[group]
    ids = panel['absent'] if group=='Absent' else panel['ids'][sl]
    views = search.visible(ids,lex)
    ranks = search.rank(views,models,w) if has_source else search.rank(views,{'Hard':models['Hard']})
    picked = read.picked(views,ranks,search.METHODS if has_source else ['Hard'])
    cue = panel['cue'][sl] if has_source else None
    choices = read.actions(len(ids),cue,picked)
    forecasts = read.predict(reader,ids,choices)
    target = panel['target'][sl]
    cost = read.costs(forecasts,target)
    hits = search.assess(views,ids,target,cue,ranks) if has_source else None
    totals = metrics.summarize(cost,hits,len(views['pos']))
    totals['raw'] = save(out/(group+'.npz'),dict(views,**ranks,**forecasts),verify)
    print(group,'hits',totals.get('hits'),'benefit',totals['vsAge4']['Hard'],flush=True)
    return totals


def main(mode,out,root,cache):
    assert __debug__ and mode in ('preflight','run','verify')
    pilot,verify = mode=='preflight',mode=='verify'
    if pilot:
        data.prepare(out,root)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.38)
    cfg = inputs(out,root,cache)
    if not pilot:
        old = load(out/'setup.json')
        assert all(old[k]==v for k,v in cfg.items()) and old['pilot']==digest(out/'pilot.npz')
        assert verify or all(v['value']==0 for v in old['observations'])
    lex,d,panel = [dict(np.load(out/(k+'.npz'))) for k in ('lex','train','panel')]
    text = stream(bank.path(root,257),'train')
    extra = bank.mask(text[d['offset'][:,None]+bank.OFFSET],lex)
    w = search.frequency(d['key'][:bank.TRAIN])
    name = train.frozen(root)
    reader = ev.load_reader(bank.path(root,435)/'DenseLong-16384.pt')
    initial = [vector(m) for m in (name,reader)]

    def unchanged():
        for model,start in zip((name,reader),initial,strict=True):
            assert torch.equal(vector(model),start)

    if pilot or verify:
        passed = qualification(out,root,cfg,d,extra,panel,lex,text,w,(name,reader),verify)
        unchanged()
        if pilot:
            write(out/'setup.json',cfg)
            return
        assert cfg==old
        if not passed:
            assert not (out/'scores.json').exists()
            write(out/'verified.json',dict(setup=digest(out/'setup.json'),decision='blocked',oracle=cfg['oracle']))
            return
    result = dict(setup=digest(out/'setup.json'))
    mined = train.mine(name,d,extra,False)
    result['mining'] = train.stats(mined,text,d)
    result['mined'] = save(out/'mining.npz',mined,verify)
    print('mining',result['mining'],flush=True)
    models = {'Name':name}
    result['training'] = {}
    for arm in train.ARMS:
        models[arm],result['training'][arm] = train.fit(mode,out,root,d,extra,mined,arm)
    del mined
    for group in ('Transfer','Familiar','Absent','Singleton'):
        result[group] = measure(out,group,panel,lex,w,reader,models,verify)
    main_panel = result['Transfer']
    result['decision'] = metrics.decide(main_panel['access'],main_panel['vsAge4']['Hard'],
                                       {k:result[k]['harm'] for k in ('Absent','Singleton')})
    unchanged()
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('F534',result['decision'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
