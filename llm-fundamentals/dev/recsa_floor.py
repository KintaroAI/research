"""F541. Protect every next-ID prediction on top of two frozen F534 forecasts."""
from pathlib import Path
import sys
import numpy as np

from subword_common import HERE,load,write,digest,observations
from recsa_protect import BUDGETS,METHODS,TOL,probability,factors,apply,diagnostics,validate

SPEC = HERE.parent/'tasks/00529-recsa-floor.json'
CODE = ('recsa_floor','recsa_protect','test_recsa_floor','audit541','subword_common')
GROUPS = dict(Transfer=slice(96,480),Familiar=slice(480,672),Absent=slice(96,480),Singleton=slice(672,768))
PRIMARY = .05


def sources(prev):
    ref,cfg = [load(prev/(k+'.json')) for k in ('verified','setup')]
    assert ref==load(prev/'scores.json') and ref['setup']==digest(prev/'setup.json')
    assert set(ref['decision'].values())=={'success'}
    assert cfg['source']==digest(prev/'source.json')
    info = load(prev/'source.json')
    for file,h in info['files'].items():
        assert h==digest(prev/file)
    for group in GROUPS:
        assert ref[group]['raw']==digest(prev/(group+'.npz'))
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    code = cfg['code']
    for k,h in code.items():
        assert h==digest(HERE/(k+'.py'))
    code.update({k:digest(HERE/(k+'.py')) for k in CODE})
    return dict(code=code,spec_sha256=digest(SPEC),f534=digest(prev/'verified.json'),numpy=np.__version__)


def pair(prev,group,sl):
    panel = dict(np.load(prev/'panel.npz'))
    rows = load(prev/'rows.json')[sl]
    raw = dict(np.load(prev/(group+'.npz')))
    t = panel['target'][sl].astype(int)
    n = len(t)
    x = panel['absent'] if group=='Absent' else panel['ids'][sl]
    assert x.shape==(n,16384) and np.all(x[:,-1]==0)
    assert len(np.unique(t))==48 and np.all(t.reshape(48,-1)==t[::n//48,None])
    assert all(int(w)==row['token'] and row['role']==int(i*3//n)
               for i,(w,row) in enumerate(zip(t,rows,strict=True)))
    assert all(row['group']==('Transfer' if group=='Absent' else group) for row in rows)
    lex = dict(np.load(prev/'lex.npz'))
    q = x[:,-33:-1]
    np.testing.assert_array_equal(np.where(lex['labels'][q],10000,q),raw['query'])
    a,r = raw['Age4_idx'],raw['Hard_idx']
    assert np.array_equal(a,np.arange(n))
    assert ((r>=0)&(r<len(raw['logits']))).all() and len(np.unique(r))==n
    top = raw['Hard_rank'][:,0]
    for j,idx in enumerate(top):
        l,h = raw['borders'][j:j+2]
        assert l+raw['Hard_score'][l:h].argmax()==idx
    assert np.all(raw['Hard_address'][:,0]==raw['pos'][top]//8*8)
    assert np.all(raw['Hard_address'][:,1]==16254)
    assert np.array_equal(raw['Hard_address'][:,2]<0,a==r)
    assert raw['logits'].shape[1]==10000
    return probability(raw['logits'][a]),probability(raw['logits'][r]),t


def raw(a,q,y):
    err,worst = diagnostics(a,q)
    return dict(first=q.argmax(1),loss=-np.log2(q[np.arange(len(y)),y]),worst=worst,error=err)


def replay(prev):
    reference = load(prev/'verified.json')
    old = {}
    for name,sl in GROUPS.items():
        a,r,y = pair(prev,name,sl)
        record = old[name] = {}
        for k,v in [('Age4',a),('Hard',r)]:
            z = raw(a,v,y)
            summary = reference[name]['reader'][k]
            assert int((z['first']==y).sum())==summary['first']
            assert abs(z['loss'].mean()-summary['bits'])<TOL
            record[k] = [summary['first'],summary['bits']]
        print(name,len(y),'prior',record,flush=True)
    return old


def outcomes(a,r):
    # No target, availability, story ID or other annotation enters this step.
    scale = factors(a,r)
    for b in BUDGETS:
        for k in METHODS:
            c = scale[b][k]
            q = apply(a,r,k,b,c)
            err,worst = validate(a,q,b)
            yield b,k,q,dict(error=err,worst=worst,scale=c,
                             bound=np.sum(np.abs(q/a-2.**(-b))<=TOL,axis=1))


def interval(x):
    m = x.reshape(3,16,-1).mean(2)
    ids = np.random.default_rng(5411).integers(16,size=(5000,3,16))
    sample = m[np.arange(3)[None,:,None],ids].mean((1,2))
    return [float(x.mean()),*np.percentile(sample,[2.5,97.5]).tolist()]


def summarize(z,start,y):
    gain = start['loss']-z['loss']
    old = start['first']==y
    first = z['first']==y
    row = dict(bits=float(z['loss'].mean()),saved=interval(gain),roles=gain.reshape(3,-1).mean(1).tolist(),
               first=int(first.sum()),lost=int((old&~first).sum()),fixed=int((first&~old).sum()),
               harm=int((gain<0).sum()),over=int((gain<-.05-TOL).sum()),max=float(-gain.min()),
               maximum=float(z['worst'].max()),error=float(z['error'].max()))
    if 'scale' in z:
        row.update(scale=float(z['scale'].mean()),bound=int(z['bound'].sum()))
    return row


def decision(saved,roles,initial,gaps):
    def tag(ok,certain):
        return 'negative' if not ok else 'success' if certain else 'inconclusive'
    assert initial>0
    return dict(protection='success',
                retention=tag(saved[0]>=initial*.5 and min(roles)>=0,saved[1]>0),
                allocation=tag(min(v[0] for v in gaps.values())>=.10,min(v[1] for v in gaps.values())>0))


def panel(a,r,y):
    age = raw(a,a,y)
    base = raw(a,r,y)
    result = dict(Age4=summarize(age,age,y),Hard=summarize(base,age,y))
    data = {'Age4':age,'Hard':base}
    for b,k,q,fields in outcomes(a,r):
        name = f'{b:.2f}'+k
        z = data[name] = dict(fields,loss=-np.log2(q[np.arange(len(y)),y]),first=q.argmax(1))
        result[name] = summarize(z,age,y)
    gaps = {}
    for control in ('Fixed','Tight'):
        gaps[control] = interval(data['0.05'+control]['loss']-data['0.05Floor']['loss'])
    result['advantages'] = gaps
    log = {'target':y,**{k+'_'+key:v for k,row in data.items() for key,v in row.items()}}
    return result,log


def main(mode,out,prev):
    assert __debug__ and mode in ('preflight','run','verify')
    cfg = sources(prev)
    cfg['reference'] = replay(prev)
    from test_recsa_floor import checks
    n = checks()
    cfg['observations'] = observations(SPEC,dict(archive=(0,4),alignment=(0,1056),previous=(0,2112),
                              forecast=(0,n),coverage=(0,10000),thresholds=(0,6)))
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        write(out/'setup.json',cfg)
        print('F541 qualification passed',flush=True)
        return
    assert cfg==load(out/'setup.json')
    scores = dict(setup=digest(out/'setup.json'))
    for name,sl in GROUPS.items():
        report,record = panel(*pair(prev,name,sl))
        path = out/(name+'.npz')
        if mode=='verify':
            with np.load(path) as v:
                assert set(v.files)==set(record)
                for k,value in record.items():
                    np.testing.assert_array_equal(v[k],value)
        else:
            assert not path.exists()
            np.savez(path,**record)
        report['raw'] = digest(path)
        scores[name] = report
        print(name,report['0.05Floor'],report['advantages'],flush=True)
    group = scores['Transfer']
    primary = group['0.05Floor']
    scores['decision'] = decision(primary['saved'],primary['roles'],group['Hard']['saved'][0],group['advantages'])
    if mode=='verify':
        assert scores==load(out/'scores.json')
    write(out/('verified.json' if mode=='verify' else 'scores.json'),scores)
    print('F541',scores['decision'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
