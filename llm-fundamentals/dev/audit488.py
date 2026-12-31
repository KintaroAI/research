"""F488. CPU replay of exact addresses, visible prices, probabilities and paired decisions."""
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load
from pairread_data import PINS

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00476-subword-pairread.json'
eq = np.testing.assert_array_equal
N = 1536
ARMS = ('Full','Pair','Rescore32')
POLICIES = ('Selective','Soft')


def near(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2.e-12)


def bits(raw):
    assert np.isfinite(raw).all()
    return np.subtract(raw[...,0],raw[...,1],dtype='f8')/np.log(2.)


def validate(out,root):
    cfg = load(out/'setup.json')
    proof = load(out/'verified.json')
    assert proof==load(out/'scores.json') and proof['setup']==digest(out/'setup.json')
    assert digest(SPEC)==cfg['spec_sha256'] and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    assert all(x['value']==0 for x in cfg['observations'])
    assert len(proof['raw'])==23
    for name,h in proof['raw'].items():
        assert digest(out/(name+'.npz'))==h
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    paths = {}
    for k,(stem,h) in PINS.items():
        p = paths[k] = root/f'exp_{k:05d}'/('001_'+stem)
        assert digest(p/'verified.json')==h==cfg['sources'][str(k)]
        info = load(p/'verified.json')
        if k in (471,479):
            assert digest(p/'records.npz')==info['raw']
        elif k==481:
            for key,value in info['raw'].items():
                assert digest(p/(key+'.npz'))==value
        elif k==483:
            assert digest(p/'setup.json')==info['setup']
    setup = load(paths[483]/'setup.json')
    assert cfg['cuts']=={k:setup[k] for k in ('old','cut')}
    for r in cfg['pilot']:
        assert min(r['recent'],r['rotated'])>=r['known']+.02
    return paths,cfg['cuts'],proof


def overlaps(pool,targets):
    """Filter on the first four IDs inside each record, then verify exact bytes."""
    wanted = set(map(bytes,targets))
    found = set()
    mask = np.zeros(1<<20,bool)
    def codes(a):
        return (a[:,0].astype('u8')*263+a[:,1]*np.uint64(19)+a[:,2]*np.uint64(7)+a[:,3])%len(mask)
    mask[codes(targets)] = True
    for j in range(33):
        cut = pool[:,j:j+32]
        short = cut[mask[codes(cut)]]
        found.update(wanted.intersection(map(bytes,short)))
    return np.array([bytes(row) in found for row in targets])


def choice(data,source,policy,cuts,recent):
    ordered = bits(data['observed']).sum(-1)
    rank = ordered.argmin(1)
    r = np.arange(len(rank))
    best = ordered[r,rank]
    ordered[r,rank] = np.inf
    gap = ordered.min(1)-best
    eq(rank,data['index'])
    eq(gap,data['gap'])
    eq(data['winner'],data['slots'][r,rank])
    old = policy=='Soft'
    high = gap>cuts['old' if old else 'cut']
    w = np.where(high,.75,.0625 if old else 0.)
    eq(w,data[policy])
    future = bits(data['future'])
    # Direct sequence likelihood, independent of the writer's iterative posterior.
    with np.errstate(divide='ignore'):
        cost = -np.logaddexp2(np.log2(1-w)-recent.sum(1),np.log2(w)-future.sum(1))
    gain = (recent.sum(1)-cost)/32
    positions = 823+127*(w>0)
    good = data['winner']==source
    return dict(High=high,Gain=gain,Positions=positions),good


def bank(out,paths,parent,b,n,loc,refs,controls,cuts):
    prefix = f'n{n}b{b}'
    permutation = parent[prefix+'Order']
    answer = np.where(loc//1024==b,np.argsort(permutation)[loc%1024],-1)
    result = dict(where=answer)
    with np.load(paths[481]/(prefix+'-rank.npz')) as index:
        eq(answer,index['truth'])
        for k in ARMS:
            key = prefix+'-'+k
            data = dict(np.load(out/(key+'.npz')))
            slots = index[k+'Top']
            eq(data['slots'],slots)
            ids = permutation[slots]
            eq(data['ids'],ids)
            assert ids.shape==(N,8) and ids.max()<n
            if k!='Pair':
                eq(slots,parent[f'n{n}'+k+'Top'][b*N:(b+1)*N])
            work = index[k+'Work']
            result[k+'-visits'] = work[:,8 if k=='Pair' else 0]
            result[k+'-tags'] = work[:,10 if k=='Pair' else 2]
            if k=='Pair':
                result['Pair-probes'] = work[:,12]
            for p in POLICIES:
                runtime,good = choice(data,answer,p,cuts,bits(refs['recent']))
                for f,v in runtime.items():
                    result[k+p+f] = v
            hit = (slots==answer[:,None]).any(1)
            assert (good<=hit).all()
            result[k+'-hit'] = good
            result[k+'-offer'] = hit
            eq(data['future'][good],refs['known'][good],strict=True)
            # A repeated (question, immutable 64-ID payload) has one observed
            # price and one future price regardless of how it was retrieved.
            for j,row in enumerate(ids):
                for r,i in enumerate(row):
                    vals = data['observed'][j,r].tobytes()
                    addr = (j,int(i))
                    assert controls[0].setdefault(addr,vals)==vals
                addr = (j,int(row[data['index'][j]]))
                vals = data['future'][j].tobytes()
                assert controls[1].setdefault(addr,vals)==vals
    return result


def sample():
    draw = np.random.default_rng(4881).integers(768,size=(5000,N))
    draw[:,768:] += 768

    def check(d,v):
        samples = np.concatenate([v[x].mean(1) for x in np.split(draw,25)])
        near(d,[v.mean(),*np.quantile(samples,[.025,.975])])
    return check


def decisions(r):
    def grade(a,b):
        return 'negative' if not a else 'success' if b else 'inconclusive'
    result = {}
    for policy,x in r['transfer'].items():
        lower = x['keep90'][1]>0 and x['missing'][1]>=-.001
        point = x['keep95'][0]>=0 and x['missing'][0]>=-.001
        result[policy] = grade(point,lower)
        if x['full'][0]<.010 or x['full'][1]<=0:
            result[policy] = 'inconclusive'
    t = r['extra']
    result['singleton'] = grade(t['present'][0]>0 and all(v>0 for v in t['by_bank'])
                               and t['missing'][0]>=-.001,
                               t['present'][1]>0 and t['missing'][1]>=-.001)
    arm = r['arms']['PairSelective']
    missing = arm['absent']
    point = all(g['worst']<=2+1.e-10 for g in arm.values()) and r['trust'][0]>=0
    point &= missing['margin'][0]<=.03 and missing['harm'][0]<=.03 and missing['gain'][0]>=-.002
    lower = r['trust'][1]>0 and missing['margin'][2]<=.03 and missing['gain'][1]>=-.002
    result['permission'] = grade(point,lower)
    return result


def inspect(table,report,ci):
    for arm in ARMS:
        hit,offer = table[arm+'-hit'],table[arm+'-offer']
        for policy in POLICIES:
            p = arm+policy
            for side,name in enumerate(('present','absent')):
                z = report['arms'][p][name]
                gain = table[p+'Gain'][side]
                high = table[p+'High'][side]
                harm = gain<(-1.e-10/32)
                wrong = high&~hit[side]
                assert z['offered']==offer[side].sum() and z['chosen']==hit[side].sum()
                assert z['high']==high.sum() and z['rejected_true']==(hit[side]&~high).sum()
                assert z['wrong_high']==wrong.sum() and z['wrong_harmed']==(wrong&harm).sum()
                assert z['harmed']==harm.sum() and z['positions']==table[p+'Positions'][side].sum()
                near(z['worst'],-32*gain.min())
                near(z['by_bank'],[v.mean() for v in np.split(gain,2)])
                for term in (('visits','tags','probes') if arm=='Pair' else ('visits','tags')):
                    near(z[term],table[arm+'-'+term][side].mean())
                ci(z['gain'],gain)
                if side:
                    ci(z['margin'],high)
                    ci(z['harm'],harm)
    for p in POLICIES:
        a,b = table['Pair'+p+'Gain'],table['Full'+p+'Gain']
        z = report['transfer'][p]
        ci(z['full'],b[0])
        ci(z['present'],a[0]-b[0])
        ci(z['missing'],a[1]-b[1])
        ci(z['keep95'],a[0]-.95*b[0])
        ci(z['keep90'],a[0]-.90*b[0])
        hit = table['Pair-hit'][0].astype(int)-table['Full-hit'][0]
        assert z['gained']==(hit==1).sum() and z['lost']==(hit==-1).sum()
    plus = table['PairSelectiveGain']-table['Rescore32SelectiveGain']
    z = report['extra']
    ci(z['present'],plus[0])
    ci(z['missing'],plus[1])
    near(z['by_bank'],[g.mean() for g in np.split(plus[0],2)])
    ci(report['trust'],table['PairSelectiveGain'][0]-.9*table['PairSoftGain'][0])
    assert report['decision']==decisions(report)


def main(out,root):
    paths,cuts,proof = validate(out,root)
    packet = dict(np.load(out/'references.npz'))
    with np.load(paths[471]/'records.npz') as z:
        source,loc,text = z['source'],z['loc'],z['text']
        eq(packet['recent'],z['Recent'])
        eq(text[:,:64],source[loc])
    recent = bits(packet['recent'])
    near(proof['recent'],recent.mean())
    ci = sample()
    ci(proof['known'],(recent-bits(packet['known'])).mean(1))
    train = np.memmap(paths[257]/'train.bin',mode='r',dtype='<u2')
    previous = dict(np.load(out/'overlap.npz'))
    rows = {}
    with np.load(paths[479]/'records.npz') as parent:
        eq(parent['query'],text[:,64:96])
        eq(parent['loc'],loc)
        for b in (0,1):
            earlier = ({},{})
            origin = parent['start'+str(b)]
            extra = train[origin[:,None]+np.arange(64)]
            for n in (1024,65536,524288):
                tag = f'n{n}b{b}'
                found = overlaps(extra[:n-1024],text[:,96:])
                assert proof['overlap'][tag]==found.sum()
                eq(found,previous[tag])
                truth = bank(out,paths,parent,b,n,loc,packet,earlier,cuts)
                rows.setdefault(n,[]).append(truth)
                print('Checked identities, decisions, sequence likelihoods',n,b,flush=True)
    for n,banks in rows.items():
        table = dict(np.load(out/f'n{n}-paired.npz'))
        for k,a in table.items():
            x,y = banks[0][k],banks[1][k]
            near(a[0],np.r_[x[:768],y[768:]])
            near(a[1],np.r_[y[:768],x[768:]])
        inspect(table,proof['results'][str(n)],ci)
    flags = [proof['results'][k]['decision'] for k in ('65536','524288')]
    order = ['negative','inconclusive','success']
    for k,val in proof['decision'].items():
        assert val==(flags[1][k] if k=='singleton' else min([x[k] for x in flags],key=order.index))
    print('Verified all paired outcomes, bounds and decisions',proof['decision'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    main(*map(Path,sys.argv[1:]))
