"""F453. Recount exposures, bits, donor pairs, intervals and decision boundaries on CPU."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from audit418 import arrays, check_intervals, digest, load, same
from audit440 import predictions
from audit449 import strata

eq = np.testing.assert_array_equal
WRITERS = ('Joint','MeanB','Predict','Recent')
SCHEDULES = dict(One=['1'],Two=['2'],Four=['4'],Blend=['1','4'])
LAYOUTS = ('1','2','4','Swap2','Swap3','Mixed','MixedSwap')
ORDER = ['negative','inconclusive','success']


def inputs(root,out,panels,cfg):
    p = root/'exp_00257/001_corpus'
    q = root/'exp_00440/001_courier'
    assert cfg['f440']==digest(q/'verified.json') and cfg['packet']==digest(out/'inputs.npz')
    v = arrays(out/'inputs.npz')
    original = arrays(q/'inputs.npz')
    eq(v['pilot'][:,48:],original['pilot'])
    with np.load(root/'exp_00348/001_gap/panel.npz') as z:
        eq(z['windows'][z['arrival'].flatten()[:512],32:120],v['pilot'])
    known = set()
    for rows in [*panels.values(),v['pilot']]:
        known.update(r[:8].tobytes() for r in rows[:,:64].reshape(-1,16))
    train = np.memmap(p/'train.bin',mode='r',dtype='<u2')
    pieces = [bytes.fromhex(h) for h in load(p/'pieces.json')]
    forbidden = set(original['held'])
    assert len(forbidden)==476
    invalid = np.array([i in forbidden or b'\n\n' in z for i,z in enumerate(pieces)])
    l = np.array([x.endswith(b'\n') for x in pieces])
    r = np.array([x.startswith(b'\n') for x in pieces])
    accepted = []
    # Independently count crossings, including those at an exterior token of a window.
    for batch in np.split(original['listener'],64):
        starts = batch[batch>=212000048]-48
        x = train[starts[:,None]+np.arange(-1,73)]
        bad = invalid[x[:,1:-1]].any(1)|(l[x[:,:-1]]&r[x[:,1:]]).any(1)
        for at,row in zip(starts[~bad],x[~bad,1:65],strict=True):
            if all(row[i:i+8].tobytes() not in known for i in range(0,64,16)):
                accepted.append(at)
    allowed = np.asarray(accepted,dtype=np.int32)
    assert len(allowed)==1751626 and sha256(allowed).hexdigest()==cfg['eligible']
    sample = np.random.Generator(np.random.PCG64(4531)).permutation(allowed)[:1048576]
    eq(sample,v['starts'],strict=True)
    assert len(np.unique(sample))==1048576
    ids = train[sample[:,None]+np.arange(72)]
    assert sha256(ids).hexdigest()==cfg['stream']
    return sha256(ids[:,64:].astype('i8')).hexdigest()


def training(out,s,target):
    t = np.arange(1,4097)
    rate = .0002*np.where(t<=128,t/128,.55+.45*np.cos(np.pi*(t-128)/(4096-128)))
    for w in WRITERS:
        starts,bank,ends = set(),set(),set()
        for schedule,lengths in SCHEDULES.items():
            arm = w+schedule
            z = s['training'][arm]
            assert z==load(out/(arm+'.json')) and z['setup']==s['setup']
            assert z['parameters']==526336 and z['steps']==4096 and z['seconds']>0
            assert z['targets']==target and z['weights']==digest(out/(arm+'.pt'))
            assert z['log']==digest(out/(arm+'.npz'))
            starts.add(z['initial'])
            ends.add(z['final'])
            bank.add(z['messages'])
            assert set(z['pilots'])=={'1024','4096'}
            for obs in z['pilots'].values():
                assert set(obs)==set(lengths) and min(v['saving'] for v in obs.values())>=.02
            log = arrays(out/(arm+'.npz'))
            same(log['rates'],rate)
            trace = log['trace']
            assert np.isfinite(trace).all() and trace.shape==(4096,5)
            if schedule!='Blend':
                np.testing.assert_allclose(trace[:,0],trace[:,2+['1','2','4'].index(lengths[0])],atol=3e-6)
        assert len(starts)==len(bank)==1 and len(ends)==4 and not starts&ends


def verdict(e,tests):
    if any(e[name]['mean']<lower for name,lower in tests):
        return 'negative'
    for name,lower in tests:
        if e[name]['ci95'][0]<=(lower if lower<0 else 0):
            return 'inconclusive'
    return 'success'


def verify_report(cost,report,early,new):
    n = len(early)//2
    def delta(a,b,where=None):
        values = a-b
        if where is None:
            where = np.ones_like(values,dtype=bool)
        def group(q):
            totals = q.sum(1)
            return totals[:n]+totals[n:]
        return group(np.where(where,values,0.)),group(where)
    x = {k:v[:,:8] for k,v in cost.items()}
    assert set(cost)==set(report['summary'])
    for label,r in report['summary'].items():
        a = x[label]
        same(r['bits'],a.mean())
        same(r['first'],a[:,0].mean())
        same(r['early'],a[early].mean())
        same(r['new'],a[new].mean())
        same(r['delayed'],cost[label][:,8:].mean())
    raw = x['Raw16']-x['Raw64']
    for w in WRITERS:
        checks = {}
        for practice in SCHEDULES:
            arm = w+practice
            one,two,four = [x[arm+i] for i in ('1','2','4')]
            baseline = x[w+'One1']
            same(report['summary'][arm+'4']['retained'],(baseline-four).sum()/raw.sum())
            def check(label,a,b,where=None):
                checks[arm,label] = delta(a,b,where)
            check('extra1',baseline,four)
            check('extra4',x[w+'One4'],four)
            check('frozen4',x[w+'4'],four)
            check('raw8',x['Raw8'],four)
            check('raw16',x['Raw16'],four)
            check('damaged',x[arm+'Swap3'],four)
            check('mean',x['MeanB'+practice+'4'],four)
            check('recent',x['Recent'+practice+'4'],four)
            check('excess',baseline,four+raw/4)
            check('early2',two,four,early)
            check('early_damage',x[arm+'Swap2'],four,early)
            check('two',two,four)
            check('new',baseline,four,new)
            check('delayed',cost[w+'One1'][:,8:],cost[arm+'4'][:,8:])
            check('original1',x[w+'1'],one)
            check('matched1',baseline,one)
            check('raw2',x['Raw2'],one)
            check('mix16',x['Raw16'],x[arm+'Mixed'])
            check('mix22',x['Raw22'],x[arm+'Mixed'])
            check('mix_damage',x[arm+'MixedSwap'],x[arm+'Mixed'])
            e = report['effects'][arm]
            def require(tags):
                return [(k,.02) for k in tags.split()]
            repeat = [('early2',.2),('early_damage',.2)]
            assert report['mixed'][arm]==verdict(e,require('mix16 mix22 mix_damage'))
            if practice=='Two':
                assert report['transfer'][arm]==verdict(e,require('two extra4 frozen4')+repeat)
            if practice!='One' and w in ('Joint','Predict'):
                long = require('extra1 extra4 frozen4 raw8 damaged mean recent')+repeat+[('excess',0.)]
                short = [('original1',-.02),('matched1',-.02),('raw2',.02)]
                assert report['four'][arm]==verdict(e,long)
                assert report['single'][arm]==verdict(e,short)
                assert report['joint'][arm]==verdict(e,long+short)
        check_intervals(report['effects'],checks,n,4532)


def main(out,root):
    cfg,s = load(out/'setup.json'),load(out/'verified.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    q = root/'exp_00449/001_chain'
    assert cfg['f449']==digest(q/'verified.json')
    for path,items in [(out,s['raw']),(q,load(q/'verified.json')['raw'])]:
        for k,h in items.items():
            assert digest(path/(k+'.npz'))==h
    panels = {k:arrays(q/(k+'Rows.npz'))['rows'] for k in ('base','other')}
    training(out,s,inputs(root,out,panels,cfg))
    print('Eligibility, schedule and checkpoints verified')
    for name,rows in panels.items():
        early,new = strata(rows,root/'exp_00257/001_corpus')
        assert (early.sum(),new.sum())==((1711,28254) if name=='base' else (701,14590))
        costs = {}
        def collect(folder,label):
            data = arrays(folder/(name+label+'.npz'))
            costs[label] = predictions(data,'direct',rows[:,48:])
        for n in (2,8,16,22,32,64):
            collect(out if n==2 else q,'Raw'+str(n))
        for w in WRITERS:
            for layout in LAYOUTS:
                collect(q,w+layout)
                for practice in SCHEDULES:
                    collect(out,w+practice+layout)
        verify_report(costs,s['reports'][name],early,new)
        print(name,'all prices and intervals agree')
    for category in ('single','four','mixed','transfer','joint'):
        for label,status in s[category].items():
            outcomes = [r[category][label] for r in s['reports'].values()]
            assert status==min(outcomes,key=ORDER.index)
    assert s['decision']==s['joint']['JointBlend']
    print('Joint Blend',s['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
