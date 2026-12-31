"""F507. Independent audit of counts, schedules, packets, baselines and decisions."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

import audit487 as older
import audit497 as prior
import audit501 as baseline
from audit418 import arrays,check_intervals,digest,load,same
from audit453 import ORDER
from audit463 import pairs,read14
from audit469 import predictions

eq = np.testing.assert_array_equal
SIDES = ('Left','Right')
SHAPES = [first+'Tree'+second for first in SIDES for second in SIDES]


def append_old(root,name,rows,prices):
    ref = root/'exp_00487/001_edgelevel'
    s = load(ref/'verified.json')
    if name!='fresh':
        for key in ('Direct','FrozenShort','Tree'):
            path = ref/(name+key+'.npz')
            assert digest(path)==s['raw'][name+key]
            prices[key] = predictions(arrays(path),rows[:,206:])


def archive(root,panels,full):
    folder = root/'exp_00501/001_edgepractice'
    f501 = load(folder/'verified.json')
    assert f501==load(folder/'scores.json') and f501['setup']==digest(folder/'setup.json')
    original = load(root/'exp_00497/001_edgefill/verified.json')
    corpus = root/'exp_00257/001_corpus'
    freq = np.array(load(corpus/'verified.json')['splits']['train']['frequencies'])
    pieces = [bytes.fromhex(v) for v in load(corpus/'pieces.json')]
    records = {}
    for name,rows in panels.items():
        if full:
            x = baseline.storage(folder,name,rows,f501,original)
            append_old(root,name,rows,x)
            tags = prior.tags(rows,pieces,freq)
            old = None if name=='fresh' else older.masks(rows,pieces,freq)
            baseline.verify(x,tags,old,f501['reports'][name])
        else:
            x = {}
            for key in SHAPES:
                fn = folder/(name+key+'.npz')
                assert digest(fn)==f501['raw'][name+key]
                x[key] = predictions(arrays(fn),rows[:,206:])
                same(x[key].mean(),f501['reports'][name]['costs'][key]['bits'])
        records[name] = {k:x[k] for k in SHAPES}
    return records


def training(out,cfg,s):
    depth = arrays(out/'schedule.npz')['depth']
    baseline.schedule(depth)
    assert sha256(depth).hexdigest()==cfg['schedule']
    expected = {k+'Tree'+label for k in SIDES for label in ('','Latest','Broken')}
    assert set(s['training'])==expected
    t = np.arange(1,4097)
    rates = .0005*np.where(t<=128,t/128,.55+.45*np.cos(np.pi*(t-128)/(4096-128)))
    for name,v in s['training'].items():
        assert v['initial']==cfg['start'] and v['final']!=v['initial']
        assert v['setup']==s['setup'] and v['group']==name.split('Tree')[0]
        assert v['params']==323100 and v['seconds']>0 and v['paid']*8==8388608
        assert v==load(out/(name+'.json')) and v['weights']==digest(out/(name+'.pt'))
        assert v['log']==digest(out/(name+'.npz'))
        assert set(v['pilots'])=={'1024','4096'}
        for p in v['pilots'].values():
            assert set(p)=={'short','deep','three'} and min(a['saving'] for a in p.values())>=.02
        rec = arrays(out/(name+'.npz'))
        same(rec['rates'],rates)
        assert np.isfinite(rec['trace']).all() and rec['trace'].shape==(4096,2)


def root_counts(tag):
    if tag.endswith(('Short','Erase')):
        return [1,1]
    triple = tag.removesuffix('Flip').removesuffix('Swap')
    if triple.endswith('Right'):
        return [2,1] if tag.endswith('Flip') else [1,2]
    if triple.endswith('Left'):
        return [1,2] if tag.endswith('Flip') else [2,1]
    return [2,2]


def interventions(out,name,rows,s,prices,ref,mask):
    contrasts = {}
    for k in SHAPES:
        for tag in ('prior','flip','erase'):
            if tag=='prior':
                other = ref[k]
            else:
                key = name+k+tag.capitalize()
                f = out/(key+'.bin')
                assert f.stat().st_size==len(rows)*28 and digest(f)==s['files'][key]['sha']
                bits = np.unpackbits(np.fromfile(f,'u1').reshape(len(rows),28),axis=1)
                eq(read14(bits[:,28:],14),rows[:,192:206])
                assert s['files'][key]['distinct']==len(set(map(bytes,bits[:,:28])))
                z = out/(key+'.npz')
                assert digest(z)==s['raw'][key]
                other = predictions(arrays(z),rows[:,206:])
            gain = other-prices[k]
            contrasts[k,tag] = pairs(gain)
            for part,keep in mask.items():
                contrasts[k,part+'_'+tag] = pairs(gain,keep)
    checks = s['reports'][name]['counts']
    assert set(contrasts)=={(k,j) for k,v in checks.items() for j in v}
    check_intervals(checks,contrasts,4096,4872)


def main(out,root):
    s,cfg = load(out/'verified.json'),load(out/'setup.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    assert cfg['spec_sha256']==digest(Path(__file__).parents[1]/'tasks/00495-subword-edgecount.json')
    ref = root/'exp_00487/001_edgelevel'
    prev = root/'exp_00497/001_edgefill'
    parent = root/'exp_00501/001_edgepractice'
    assert cfg['f501']==digest(parent/'verified.json')
    plan = load(parent/'setup.json')
    for k in ('f487','f491','f497','initial','schedule','features','practice','controls','quarter','models','writer','leaf'):
        assert plan[k]==cfg[k]
    panels,pieces,freq,ancestor = older.inputs(root,ref,load(ref/'setup.json'))
    assert load(prev/'source.json')['packet']==digest(prev/'selection.npz')
    panels['fresh'] = arrays(prev/'selection.npz')['fresh']
    f497 = load(prev/'verified.json')
    references = archive(root,panels,False)
    training(out,cfg,s)
    main_prices = {k:v for k,v in s['raw'].items() if not k.endswith(('Flip','Erase'))}
    assert len(s['raw'])-len(main_prices)==32
    keys = {k for k in s['raw'] if k not in f497['raw']}
    assert keys==set(s['routing'])
    for k,values in s['routing'].items():
        assert values==root_counts(k)
    print('Training budgets, input windows, child sizes and pilot checks verified')
    for name,rows in panels.items():
        x = baseline.storage(out,name,rows,dict(s,raw=main_prices),f497)
        append_old(root,name,rows,x)
        old = None if name=='fresh' else older.masks(rows,pieces,freq)
        tags = prior.tags(rows,pieces,freq)
        assert cfg['counts'][name]=={k:int(v.sum()) for k,v in tags.items()}
        baseline.verify(x,tags,old,s['reports'][name])
        interventions(out,name,rows,s,x,references[name],tags)
        print(name,'bytes, scores, counts, paired controls and decisions verified')
    for k in SHAPES:
        def beats(*labels):
            return min(v['counts'][k][j]['ci95'][0] for v in s['reports'].values() for j in labels)>0
        assert s['counts'][k]==dict(improved=beats('prior'),improved_earlier=beats('earlier_prior'),
            oriented=beats('flip','erase'),oriented_earlier=beats('earlier_flip','earlier_erase'))
    for side,opposite in [SIDES,SIDES[::-1]]:
        aggr = s['schedules'][side]
        for test,suffix in [('seen',side),('held',opposite),('old','')]:
            key = 'retention' if test=='old' else 'tests'
            relevant = [v[key][side+'Tree'+suffix] for k,v in s['reports'].items()
                        if test!='old' or k!='fresh']
            for item,v in aggr[test].items():
                values = [a[item] for a in relevant]
                assert v==(all(values) if item in ('earlier','better') else min(values,key=ORDER.index))
        assert aggr['all_practiced']==min((aggr['seen']['utility'],aggr['old']['retained']),key=ORDER.index)
    assert s['decision']==s['schedules']['Right']['seen']['utility']
    print('Primary',s['decision'],'schedules',s['schedules'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
