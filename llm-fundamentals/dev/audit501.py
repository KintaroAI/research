"""F501. Reconstruct practice budgets, temporal grouping and paired outcomes on CPU."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

import audit487 as older
import audit497 as prior
from audit418 import arrays,check_intervals,digest,load,same
from audit453 import ORDER,verdict
from audit463 import pairs,read14
from audit469 import predictions

eq = np.testing.assert_array_equal
SIDES = ('Left','Right')


def schedule(actual):
    generator = np.random.default_rng(4911)
    count = np.zeros((4096,256),'u1')+4
    for row in count:
        order = generator.permutation(128)
        row[order[:16]] = 2
        row[order[16:32]] = 3
        row[128:] = row[:128]
    eq(actual,count)
    assert [int((actual==k).sum()) for k in (2,3,4)]==[131072,131072,786432]


def training(out,cfg,s):
    masks = arrays(out/'schedule.npz')['depth']
    schedule(masks)
    assert sha256(masks).hexdigest()==cfg['schedule']
    t = np.arange(1,4097)
    rate = .0005*np.where(t<=128,t/128,.55+.45*np.cos(np.pi*(t-128)/(4096-128)))
    names = {k+'Tree'+suffix for k in SIDES for suffix in ('','Latest','Broken')}
    assert set(s['training'])==names
    for name,entry in s['training'].items():
        assert entry==load(out/(name+'.json')) and entry['setup']==s['setup']
        assert entry['initial']==cfg['initial'] and entry['initial']!=entry['final']
        assert entry['params']==322076 and entry['paid']*8==8388608 and entry['seconds']>0
        assert entry['weights']==digest(out/(name+'.pt')) and entry['log']==digest(out/(name+'.npz'))
        assert entry['group']==name.split('Tree')[0]
        assert set(entry['pilots'])=={'1024','4096'}
        for v in entry['pilots'].values():
            assert set(v)=={'three','short','deep'} and min(x['saving'] for x in v.values())>=.02
        rec = arrays(out/(name+'.npz'))
        assert np.isfinite(rec['trace']).all() and rec['trace'].shape==(4096,2)
        same(rec['rates'],rate)


def storage(out,name,rows,s,f497):
    n = len(rows)
    payload = {}
    for key,info in s['files'].items():
        if not key.startswith(name):
            continue
        if key in f497['files']:
            assert info==f497['files'][key]
        path = out/(key+'.bin')
        assert digest(path)==info['sha'] and path.stat().st_size==info['size']==n*info['stride']
        payload[key[len(name):]] = np.fromfile(path,'u1').reshape(n,-1)
    signs,prices = {},{}
    for key,h in s['raw'].items():
        if not key.startswith(name):
            continue
        if key in f497['raw']:
            assert f497['raw'][key]==h
        tag = key[len(name):]
        f = out/(key+'.npz')
        assert digest(f)==h
        prices[tag] = predictions(arrays(f),rows[:,206:])
        bits = np.unpackbits(payload[tag],axis=1)
        if tag.startswith('Raw'):
            size = 110 if tag=='Raw110' else 158
            expected = rows[:,206-size:206].copy()
            if tag=='RawBSwap':
                expected[:,:48] = np.roll(expected[:,:48],n//2,axis=0)
            eq(read14(bits,size),expected)
        else:
            assert bits.shape==(n,224)
            eq(read14(bits[:,28:],14),rows[:,192:206])
            signs[tag] = bits[:,:28]
            assert s['files'][key]['distinct']==len(set(map(bytes,signs[tag])))
    assert len(prices)==(31 if name=='fresh' else 43)
    for group in SIDES:
        arm = group+'Tree'
        for label in [arm,arm+'Latest',arm+'Broken']:
            eq(prior.q4(payload[label+'CD'])>0,signs[label+'Short'])
            if name!='fresh':
                parents = payload[label+'Branches']
                eq(parents[:,14:],payload[label+'CD'])
                if label.endswith('Latest'):
                    eq(parents[:,:14],parents[:,14:])
                if label==arm:
                    for tweak in ('FirstSwap','Reverse'):
                        eq(parents[:,14:],payload[label+tweak+'Branches'][:,14:])
        assert not np.array_equal(payload[arm+'BC'],payload[arm+'BCSwap'])
    return prices


def verify(x,mask,original,report):
    assert set(x)==set(report['costs'])
    for k,v in x.items():
        rec = report['costs'][k]
        same(v.mean(),rec['bits'])
        for part,flag in mask.items():
            same(v[flag].mean(),rec[part])
    contrasts = {}
    for group in SIDES:
        arm = group+'Tree'
        for side in SIDES:
            key = arm+side
            refs = [('swap',key+'Swap'),('short','Short'),('own',arm+'Short'),
                    ('quarter','QuarterTree'+side),('latest',arm+'Latest'+side),
                    ('broken',arm+'Broken'+side)]
            for label,ref in refs:
                v = x[ref]-x[key]
                contrasts[key,label] = pairs(v)
                for tag,m in mask.items():
                    if tag=='earlier' or label in ('quarter','short'):
                        contrasts[key,tag+'_'+label] = pairs(v,m)
            e = report['effects'][key]
            def rules(items):
                return [(prefix+k,v) for prefix,v in [('',.005),('earlier_',.10)] for k in items]
            checks = rules(('short','own','swap'))
            full = checks+rules(('latest','broken'))
            assert report['tests'][key]==dict(utility=verdict(e,checks),matched=verdict(e,full),
                better=e['quarter']['ci95'][0]>0,earlier=e['earlier_quarter']['ci95'][0]>0)
        if original is None:
            assert not report['retention']
            continue
        mapping = [('retained','FrozenShort'),('practiced','Short'),('latest',arm+'Latest'),
                   ('deep','Tree'),('direct','Direct'),('short','Short'),('frozen','FrozenShort'),
                   ('broken',arm+'Broken'),('pair',arm+'PairSwap')]
        for key,ref in mapping:
            v = x[ref]-x[arm+'Short' if key in ('retained','practiced') else arm]
            contrasts[arm,key] = pairs(v)
            if key in ('pair','short','latest'):
                contrasts[arm,'old_'+key] = pairs(v,original['old'])
        contrasts[arm,'first_swap'] = pairs(x[arm+'FirstSwap']-x[arm],original['first'])
        e = report['effects'][arm]
        check = [(k,.01) for k in ('latest','short','broken','frozen','pair')]
        check += [(k,.10) for k in ('old_pair','old_latest','old_short','first_swap')]
        def boundary(items):
            return 'negative' if any(e[k]['mean']<=v for k,v in items) else verdict(e,items)
        use = verdict(e,check)
        deep = boundary([('deep',-.005),('direct',-.01)])
        short = boundary([('practiced',-.01),('retained',-.01)])
        assert report['retention'][arm]==dict(utility=use,shallow=short,deep=deep,
                                              retained=min((use,deep,short),key=ORDER.index))
    assert set(contrasts)=={(k,j) for k,h in report['effects'].items() for j in h}
    check_intervals(report['effects'],contrasts,4096,4872)


def main(out,root):
    s,cfg = load(out/'verified.json'),load(out/'setup.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    assert cfg['spec_sha256']==digest(Path(__file__).parents[1]/'tasks/00489-subword-edgepractice.json')
    ref = root/'exp_00487/001_edgelevel'
    mid = root/'exp_00491/001_edgemix'
    prev = root/'exp_00497/001_edgefill'
    for key,p in [('f487',ref),('f491',mid),('f497',prev)]:
        assert cfg[key]==digest(p/'verified.json')
        assert load(p/'verified.json')==load(p/'scores.json')
    panels,pieces,freq,ancestor = older.inputs(root,ref,load(ref/'setup.json'))
    assert load(prev/'source.json')['packet']==digest(prev/'selection.npz')
    panels['fresh'] = arrays(prev/'selection.npz')['fresh']
    f487,f497 = load(ref/'verified.json'),load(prev/'verified.json')
    assert cfg['features']==f487['features']==load(mid/'setup.json')['features']
    assert cfg['controls']==load(prev/'setup.json')['controls']
    assert cfg['quarter']==load(mid/'verified.json')['training']['QuarterTree']['final']
    assert cfg['practice']==load(ref/'setup.json')['practice']
    training(out,cfg,s)
    print('All schedules, training budgets, original inputs and pilot checks verified.')
    for name,rows in panels.items():
        x = storage(out,name,rows,s,f497)
        pieces_old = None
        if name!='fresh':
            older.storage(ref,name,rows,f487,ancestor)
            pieces_old = older.masks(rows,pieces,freq)
            for label in ('FrozenShort','Tree','Direct'):
                key = name+label
                f = ref/(key+'.npz')
                assert f487['raw'][key]==digest(f)
                x[label] = predictions(arrays(f),rows[:,206:])
        mark = prior.tags(rows,pieces,freq)
        assert min(cfg['counts'][name].values())>=100
        assert cfg['counts'][name]=={k:int(v.sum()) for k,v in mark.items()}
        verify(x,mark,pieces_old,s['reports'][name])
        print(name,'records, targets, measures and paired decisions verified')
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
