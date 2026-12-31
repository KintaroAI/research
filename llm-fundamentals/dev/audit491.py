"""F491. Verify depth schedules, packets and practical gates on CPU without a reader."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

import audit487 as old
from audit418 import arrays,check_intervals,digest,load,same
from audit453 import verdict,ORDER
from audit463 import pairs,read14
from audit469 import predictions

eq = np.testing.assert_array_equal
GROUPS = ('Quarter','Eighth','Half','Repeat')
TRIPLES = ('Frozen','Short','Tree',*(k+'Tree' for k in (*GROUPS,'Omit')))


def schedules(table,hashes):
    for seed in (4911,4912):
        rng = np.random.default_rng(seed)
        masks = {'Repeat':32} if seed==4912 else {'Eighth':16,'Quarter':32,'Half':64}
        for i in range(4096):
            order = rng.permutation(128)
            for name,n in masks.items():
                choice = np.sort(order[:n])
                actual = np.flatnonzero(table[name][i])
                assert np.array_equal(actual,np.r_[choice,choice+128])
    eq(table['Quarter'],table['Omit'])
    for k,v in table.items():
        assert v.dtype==bool and v.shape==(4096,256)
        assert sha256(np.ascontiguousarray(v)).hexdigest()==hashes[k]


def training(out,cfg,s,ref):
    assert cfg['features']==ref['features'] and cfg['initial']==ref['training']['Tree']['initial']
    schedules(arrays(out/'schedule.npz'),cfg['masks'])
    t = np.arange(1,4097)
    rates = .0005*np.where(t<=128,t/128,.55+.45*np.cos(np.pi*(t-128)/(4096-128)))
    labels = {'OmitTree'}|{d+'Tree'+c for d in GROUPS for c in ('','Latest','Broken')}
    assert set(s['training'])==labels
    for k,r in s['training'].items():
        assert r==load(out/(k+'.json')) and r['setup']==s['setup']
        assert r['log']==digest(out/(k+'.npz')) and r['weights']==digest(out/(k+'.pt'))
        assert r['initial']==cfg['initial'] and r['initial']!=r['final'] and r['seconds']>0
        assert r['params']==322076 and r['schedule']==k.split('Tree')[0]
        assert r['paid']==(786432 if k=='OmitTree' else 1048576)
        assert set(r['pilots'])=={'1024','4096'}
        for diagnostic in r['pilots'].values():
            assert set(diagnostic)=={'short','deep'}
            assert min(x['saving'] for x in diagnostic.values())>=.02
        z = arrays(out/(k+'.npz'))
        assert z['trace'].shape==(4096,2) and np.isfinite(z['trace']).all()
        same(z['rates'],rates)


def earlier(rows,pieces,freq):
    useful = {i for i,p in enumerate(pieces) if freq[i]<=400000 and
              any(65<=c<=90 or 97<=c<=122 for c in p)}
    mark = np.zeros((len(rows),8),dtype=bool)
    for i,r in enumerate(rows):
        other = rows[(i+len(rows)//2)%len(rows),48:96]
        for j,t in enumerate(r[206:]):
            mark[i,j] = t in useful and t in r[48:96] and t not in other and t not in r[96:206+j]
    return mark


def storage(out,name,rows,s,ref):
    n = len(rows)
    short = {}
    branches,roots = {},{}
    for k,m in s['files'].items():
        if not k.startswith(name):
            continue
        f = out/(k+'.bin')
        assert digest(f)==m['sha'] and f.stat().st_size==m['size']==n*m['stride']
        tag = k[len(name):]
        data = np.fromfile(f,dtype='u1').reshape(n,-1)
        bits = np.unpackbits(data,axis=1)
        if tag=='RawBSwap':
            target = rows[:,48:206].copy()
            target[:,:48] = np.roll(target[:,:48],n//2,axis=0)
            eq(read14(bits,158),target)
        elif tag.endswith(('BC','CD','BCSwap')):
            assert m['stride']==14
            short[tag] = bits[:,::4]
        elif tag.endswith('Branches'):
            assert m['stride']==28 and m['bits']==4
            branches[tag] = bits.reshape(n,2,28,4)
        else:
            assert m['stride']==28
            eq(read14(bits[:,28:],14),rows[:,192:206])
            roots[tag] = bits[:,:28]
            assert m['distinct']==len(set(map(bytes,roots[tag])))
    root_names = {k[len(name):] for k in s['raw'] if k.startswith(name)}-{'RawBSwap'}
    assert set(roots)==root_names and len(branches)==23 and len(short)==24
    for k in (*GROUPS,'Omit'):
        label = k+'Tree'
        for suffix in ('','Latest','Broken') if k!='Omit' else ('',):
            adjust = label+suffix
            v = branches[adjust+'Branches']
            eq(v[:,1,:,0],roots[adjust+'Short'])
            if suffix=='Latest':
                eq(v[:,1],v[:,0])
        for change in ('FirstSwap','Reverse'):
            eq(branches[label+change+'Branches'][:,1],branches[label+'Branches'][:,1])
    for k in TRIPLES:
        label = 'Short' if k=='Short' else k+'Short'
        if label in roots:
            expected = roots[label]
        else:
            prior = ref/(name+label+'.bin')
            expected = np.unpackbits(np.fromfile(prior,dtype='u1').reshape(n,28),axis=1)[:,:28]
        eq(short[k+'CD'],expected)


def verify(x,masks,control,report):
    n = len(x['Raw110'])//2
    age = masks['earlier']
    assert control['earlier']==age.sum()>=100
    delta = x['Raw110']-x['Raw158']
    raw = {('r','broad'):pairs(delta),('r','repeat'):pairs(delta,age),
           ('r','swapped'):pairs(x['RawBSwap']-x['Raw158'],age)}
    check_intervals({'r':control['effects']},raw,n,4872)
    assert verdict(control['effects'],[('broad',.005),('repeat',.20),('swapped',.20)])=='success'
    assert set(x)==set(report['costs'])
    for k,v in x.items():
        rec = report['costs'][k]
        same(rec['bits'],v.mean())
        same(rec['initial'],v[:,0].mean())
        for name,m in masks.items():
            same(rec[name],v[m].mean())
    terms = {}
    for arm in GROUPS:
        name = arm+'Tree'
        refs = [('frozen','FrozenShort'),('latest',name+'Latest'),('pair',name+'PairSwap'),
                ('short','Short'),('own',name+'Short'),('deep','Tree'),('broken',name+'Broken'),
                ('direct','Direct'),('omit','OmitTree')]
        for key,baseline in refs:
            diff = x[baseline]-x[name]
            terms[arm,key] = pairs(diff)
            if key in ('latest','short','own','pair','deep'):
                for tag in ('new','old'):
                    terms[arm,tag+'_'+key] = pairs(diff,masks[tag])
        terms[arm,'first_swap'] = pairs(x[name+'FirstSwap']-x[name],masks['first'])
        short = x[name+'Short']
        for key,baseline in [('shallow','TreeShort'),('practiced','Short'),
                             ('retained','FrozenShort'),('omitted','OmitTreeShort')]:
            terms[arm,key] = pairs(x[baseline]-short)
        for part in ('old','new'):
            terms[arm,part+'_shallow'] = pairs(x['TreeShort']-short,masks[part])
    for k in TRIPLES:
        shallow = k+'Short' if k!='Short' else 'Short'
        for suffix in ('Right','Left'):
            name = k+suffix
            for tag,other in [('own',shallow),('swap',name+'Swap'),('short','Short')]:
                terms[name,tag] = pairs(x[other]-x[name])
                terms[name,'earlier_'+tag] = pairs(x[other]-x[name],age)
        terms['shapes',k] = pairs(x[k+'Right']-x[k+'Left'])
    effects = report['effects']
    assert set(terms)=={(k,j) for k,v in effects.items() for j in v}
    check_intervals(effects,terms,n,4872)
    def tolerance(e,rules):
        if any(e[k]['mean']<=v for k,v in rules):
            return 'negative'
        return verdict(e,rules)
    for arm in GROUPS:
        e = effects[arm]
        primary = [(k,.01) for k in ('short','latest','broken','frozen','pair')]
        primary += [(k,.10) for k in ('old_short','old_latest','old_pair','first_swap')]
        use = verdict(e,primary)
        hold = tolerance(e,[('practiced',-.01),('retained',-.01)])
        deep = tolerance(e,[('deep',-.005),('direct',-.01)])
        improved = min(e[k]['ci95'][0] for k in ('shallow','omitted'))>0
        assert report['mixed'][arm]==dict(utility=use,hold=hold,deep=deep,improve=improved,
                                          joint=min((use,hold,deep),key=ORDER.index))
    for model in TRIPLES:
        for k in ('Left','Right'):
            key = model+k
            tests = [(p+base,.10 if p else .005) for p in ('','earlier_') for base in ('own','swap','short')]
            assert verdict(effects[key],tests)==report['transfer'][key]


def main(out,root,cache):
    cfg,s = load(out/'setup.json'),load(out/'verified.json')
    assert cfg['spec_sha256']==digest(Path(__file__).parents[1]/'tasks/00479-subword-edgemix.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    ref = root/'exp_00487/001_edgelevel'
    assert cfg['f487']==digest(ref/'verified.json')
    orig = load(ref/'verified.json')
    initial = load(ref/'setup.json')
    panels,pieces,freq,parent = old.inputs(root,ref,initial)
    assert initial['practice']==cfg['practice']
    training(out,cfg,s,orig)
    print('All assignments, ordered targets and practice budgets verified')
    for name,rows in panels.items():
        old.storage(ref,name,rows,orig,parent)
        storage(out,name,rows,s,ref)
        prices = {}
        for folder,record in [(ref,orig),(out,s)]:
            for k,h in record['raw'].items():
                if k.startswith(name):
                    path = folder/(k+'.npz')
                    assert h==digest(path) and k[len(name):] not in prices
                    prices[k[len(name):]] = predictions(arrays(path),rows[:,206:])
        marks = old.masks(rows,pieces,freq)
        marks['earlier'] = earlier(rows,pieces,freq)
        verify(prices,marks,cfg['controls'][name],s['reports'][name])
        print(name,'records, two depths, both three-leaf shapes, intervals and decisions verified')
    reports = s['reports'].values()
    for group in GROUPS:
        for key,v in s['mixed'][group].items():
            values = [r['mixed'][group][key] for r in reports]
            assert v==(all(values) if key=='improve' else min(values,key=ORDER.index))
    for k,v in s['transfer'].items():
        assert v==min((r['transfer'][k] for r in reports),key=ORDER.index)
    assert s['decision']==s['mixed']['Quarter']['joint']
    print('Primary',s['decision'],'mixed',s['mixed'],'transfer',s['transfer'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
