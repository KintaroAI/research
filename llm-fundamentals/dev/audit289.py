"""F289 CPU recount from serialized data only, including reused F284 controls."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from audit257 import digest,load
from audit276 import credit
from audit283 import close,trigrams,check_text
from audit284 import fidelity,four,key_matrix,packet,unprojected

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00277-subword-preserve.json'
ARMS = ('Both','Current')


def provenance(out,paths):
    data,cfg,plan = load(out/'verified.json'),load(out/'setup.json'),load(SPEC)
    assert data==load(out/'scores.json') and data['setup']==digest(out/'setup.json')
    assert digest(SPEC)==cfg['spec_sha256'] and digest(SPEC.with_suffix('.md'))==plan['plan_sha256']
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for g,x in zip(plan['input']+plan['control']+plan['measurement'],cfg['observations'],strict=True):
        assert g['metric']==x['metric'] and g['group']==x['group'] and x['count']>=g['min_count']
        assert g['op']=='==' and g['limit']==x['value']==0
    refs = {}
    for i,f in zip((257,263,276,278,281,283,284),paths,strict=True):
        assert digest(f/'verified.json')==cfg[f'f{i}']
        r = refs[i] = load(f/'verified.json')
        assert r==load(f/'scores.json') and digest(f/'setup.json')==r['setup']
    for tag,h in data['raw'].items():
        assert digest(out/(tag+'.npz'))==h
    assert len(data['raw'])==10
    for n in ARMS:
        assert digest(out/(n+'.pt'))==data['training'][n]['weights']
    return data,cfg,refs


def updates(out,f257,f284,data,cfg,refs):
    rng = np.random.default_rng(2831)
    indices = np.concatenate([rng.permutation(1024)+16 for _ in range(8)])
    assert sha256(indices).hexdigest()==cfg['order']
    step = np.arange(1,8193)
    lr = .00005*np.where(step<=256,step/256,.55+.45*np.cos(np.pi*(step-256)/7936))
    val = np.fromfile(f257/'validation.bin',dtype='<u2')[np.arange(256)[:,None]*384+np.arange(64)]
    assert digest(f284/'Synopsis-updates.npz')==refs[284]['raw']['Synopsis-updates']
    with np.load(f284/'Synopsis-updates.npz') as base:
        first = base['stats'][0]
    for name,n in zip(ARMS,(8,6)):
        with np.load(out/(name+'-updates.npz')) as a:
            np.testing.assert_array_equal(a['order'],indices)
            np.testing.assert_allclose(a['rates'],lr,rtol=1e-6,atol=0)
            assert cfg['rates']==sha256(a['rates']).hexdigest()
            assert cfg['partition']==sha256(a['rows']).hexdigest()
            bins = a['order'][:,None]*256+a['rows']
            np.testing.assert_array_equal(np.sort(bins.ravel()),np.arange(4096,1040*256))
            z = a['stats'].astype('f8')
            assert z.shape==(8192,n) and np.isfinite(z).all() and z.min()>=0
            np.testing.assert_allclose(z[:,0],z[:,1]+z[:,4:].mean(1)*4,rtol=1e-6)
            np.testing.assert_allclose(z[0,[1,3]],first[[0,2]],rtol=1e-5,atol=1e-6)
            if name=='Both':
                np.testing.assert_array_equal(z[0,4:6],z[0,6:])
        m = data['training'][name]
        assert m['steps']==8192 and set(map(int,m['history']))=={0,256,1024,2048,4096,8192}
        with np.load(out/(name+'-val.npz')) as a:
            assert fidelity(a['pp'],val)==m['history']['8192']['accuracy']


def retained(out,f257,f263,data,refs):
    assert digest(f263/'Mean.npz')==refs[263]['updates']['Mean']['raw']
    ids = np.fromfile(f257/'report.bin',dtype='<u2')[np.arange(2048)[:,None]*768+np.arange(64)]
    with np.load(f263/'Mean.npz') as a:
        old,oo = a['wire3'],a['pred'][3,0]
    for name in ARMS:
        with np.load(out/(name+'-report.npz')) as f:
            for k,x in [('old',old),('oo',oo),('ids',ids)]:
                np.testing.assert_array_equal(f[k],x)
            for k in ('old','new'):
                packet(f[k],len(ids))
            for k in ('on','nn'):
                np.testing.assert_array_equal(np.roll(f[k],1024,axis=0),f['donor_'+k])
            tests = ('oo','on','no','nn','donor_on','donor_nn')
            rates = {k:fidelity(f[k],ids) for k in tests}
            assert data['recall'][name]==rates
            for k in rates:
                close((f[k]==ids).mean(0),data['positions'][name][k])
            keep = all(rates[k]['token']>=.95 and rates[k]['token']-rates['donor_'+k]['token']>=.30
                       for k in ('on','nn'))
            assert keep==data['verdicts'][name]['retention']


def search(out,f257,f276,f278,f283,f284,data,refs):
    for k in ('inputs.npz','labels.npz'):
        assert digest(f278/k)==refs[278]['raw'][k]
    with np.load(f278/'labels.npz') as a,np.load(f278/'inputs.npz') as b:
        t,r,other = a['hard_truth'],a['hard_rival'],a['random_truth']
        q,p = b['hard_queries'],b['hard_passages']
    pieces = [bytes.fromhex(v) for v in load(f257/'pieces.json')]
    def score(matrix,rec):
        hits = credit(matrix,t,r)
        per = hits.mean((1,2))
        close(per,rec['episodes'])
        close(hits.mean((0,2)),[rec['forward'],rec['backward']])
        close(hits.mean(),rec['estimate'])
        return per
    baselines = dict(trigram=score(trigrams(q,p,pieces),refs[278]['lexical']['hard']['trigram']['two']))
    for label,arm,key in [('original','Mean','Root'),('hidden','Dense','Hidden')]:
        path = f276/(arm+'-hard.npz')
        assert digest(path)==refs[276]['raw'][path.stem]
        with np.load(path) as a:
            baselines[label] = score(a[key],refs[276]['views']['hard'][arm][key]['two'])
    for label,source,num,arm in [('fixed',f283,283,'Synopsis'),('unprotected',f284,284,'Synopsis'),
                                 ('Shift',f284,284,'Shift')]:
        for split in ('val','hard'):
            tag = arm+'-'+split
            assert digest(source/(tag+'.npz'))==refs[num]['raw'][tag]
        v = refs[num]['views']['hard'][arm]
        baselines[label] = score(key_matrix(source,arm,'hard',v)[0],v['key']['two'])
    roots,valid = {},{}
    for name in ARMS:
        v = data['views']['hard'][name]
        s,valid[name] = key_matrix(out,name,'hard',v)
        baselines[name] = score(s,v['key']['two'])
        four(s,t,v['key']['four'])
        roots[name] = score(unprojected(out,name,'hard'),data['roots']['hard'][name]['two'])
        u = data['views']['random'][name]
        four(key_matrix(out,name,'random',u)[0],other,u['key']['four'])
        four(unprojected(out,name,'random'),other,data['roots']['random'][name]['four'])
        with np.load(out/(name+'-hard.npz')) as a:
            check_text(a,a,(p,q),t,r,credit(s,t,r),v['detail']['two'])
    draws = np.random.default_rng(2751).integers(128,size=(5000,128))
    for n in ARMS:
        margins = {}
        for k,v in dict(baselines,root=roots[n]).items():
            if k==n:
                continue
            d = baselines[n]-v
            rec = data['paired']['hard'][n][k]['two']
            bounds = np.quantile(d[draws].mean(1),[.025,.975])
            close(d.mean(),rec['estimate'])
            close(bounds,rec['ci95'])
            margins[k] = bounds[0]
        z = data['views']['hard'][n]['key']['two']
        ok = (valid[n] and baselines[n].mean()>=.60 and min(z['forward'],z['backward'])>.5
              and margins['unprotected']>-.05)
        rec = data['verdicts'][n]
        assert ok==rec['search'] and (ok and rec['retention'])==(rec['decision']=='success')
    assert data['verdicts']['Both']['decision']==data['decision']


def audit(out,f257,f263,f276,f278,f281,f283,f284):
    data,cfg,refs = provenance(out,(f257,f263,f276,f278,f281,f283,f284))
    assert digest(f281/'pairs.npz')==refs[281]['raw']
    for k in ('validation','report'):
        assert digest(f257/(k+'.bin'))==refs[257]['splits'][k]['sha']
    updates(out,f257,f284,data,cfg,refs)
    retained(out,f257,f263,data,refs)
    search(out,f257,f276,f278,f283,f284,data,refs)
    print('F289 independent CPU recount passed',data['verdicts'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==9
    audit(*map(Path,sys.argv[1:]))
