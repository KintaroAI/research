"""F337. Independent CPU reconstruction of the mentor, both search panels and gated comparisons."""
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load
from audit327 import fp,interval,win,gallery
from audit328 import recount

HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00325-subword-mentor.json'
NEW=('Displaced','Neighbor','Visible')
PANELS=('f313','f328')


def close(a,b,tol=1e-12):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol,equal_nan=False)


def equal(a,b):
    np.testing.assert_array_equal(a,b,strict=True)


def schedule(f257,c):
    data=np.memmap(f257/'train.bin',dtype='<u2',mode='r')
    offsets=np.random.default_rng(3272).integers(0,len(data)-63,size=262144)
    assert fp(offsets)==c['start']
    clean=data[offsets[:,None]+np.arange(64)]
    changed=clean.copy()
    gen=np.random.default_rng(3273)
    at=gen.random(clean.shape,dtype='f4').argsort(axis=1)[:,:8]
    changed[np.arange(len(clean))[:,None],at]=gen.integers(0,10000,size=at.shape,dtype='<u2')
    assert fp(np.stack([clean,changed],axis=1))==c['training']
    step=np.arange(1,8193,dtype='f8')
    drop=.1+.45*(1+np.cos(np.pi*(step-256)/7936))
    assert fp((.00005*np.where(step<=256,step/256,drop)).astype('f4'))==c['lr']
    assert c['steps']==8192 and c['records']==262144 and c['subwords']==clean.size
    for split,n,stride,key in [('validation',256,384,'val'),('report',2048,768,'report')]:
        seq=np.memmap(f257/(split+'.bin'),dtype='<u2',mode='r')
        block=seq[np.arange(n)[:,None]*stride+np.arange(64)]
        assert fp(block.astype('i8'))==c[key]
    return block


def sources(out,root,r):
    c=load(out/'setup.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    assert digest(SPEC)==c['spec_sha256'] and load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for name,h in c['code'].items():
        assert digest(HERE/(name+'.py'))==h
    agreement=c['agreement']
    assert 0<=agreement['worst']<.001 and min(agreement['train'],agreement['gallery'])>=.999
    gates=load(SPEC)
    records={v['group']:v for v in c['observations']}
    for item in gates['input']+gates['measurement']+gates['control']:
        v=records[item['group']]
        assert v['count']>=item['min_count'] and v['value']==item['limit']==0
    paths={}
    prior={}
    for n,slug in [(257,'corpus'),(313,'filtered'),(314,'dose'),(326,'lexicon'),
                   (327,'sibling'),(328,'fresh')]:
        path=paths[n]=root/f'exp_{n:05d}'/('001_'+slug)
        assert digest(path/'verified.json')==c[f'f{n}']
        a=prior[n]=load(path/'verified.json')
        assert a==load(path/'scores.json') and digest(path/'setup.json')==a['setup']
    for split,t in prior[257]['splits'].items():
        assert digest(paths[257]/(split+'.bin'))==t['sha']
    for suffix,k in (('pt','weights'),('npz','raw')):
        assert digest(paths[314]/('Eight.'+suffix))==prior[314]['updates']['Eight'][k]
    base=load(paths[327]/'setup.json')
    for k in ('initial','parameters','records','steps','start','training','gallery','val','report','lr'):
        assert c[k]==base[k]
    for name in ('Start','Copy','Sibling'):
        assert digest(paths[327]/(name+'.npz'))==prior[327]['raw'][name]
        if name!='Start':
            assert digest(paths[327]/(name+'.pt'))==prior[327]['training'][name]['weights']
    panels={}
    fresh=load(paths[328]/'setup.json')
    for n,h,scans in ((313,prior[313]['raw'],prior[313]['training']),
                      (328,fresh['panel'],fresh['history'][-1]['training'])):
        assert not any(z['hits'] for z in scans.values())
        path=paths[n]/'panel.npz'
        assert digest(path)==h
        panels[f'f{n}']=dict(np.load(path))
    weights=paths[326]/'Adjacent-weights.npz'
    assert digest(weights)==prior[326]['raw']['Adjacent-weights']==c['fixed']
    assert digest(paths[326]/'Adjacent.npz')==prior[326]['raw']['Adjacent']
    with np.load(weights) as params:
        flat=np.concatenate([params[key].ravel() for key in ('idf','table','linear')])
        assert fp(flat)==c['teacher_id'] and flat.size==c['teacher_size']
    return schedule(paths[257],c),paths[327],panels,weights


def mentor(test,weights):
    """Clean 16-ID subspans, row standardization, then feature standardization across 8192 spans."""
    with np.load(weights) as z:
        table=z['table'].astype(float)
        w=z['idf'].astype(float)
        linear=z['linear'].astype(float)
    ids=test.reshape(-1,16)
    pooled=(table[ids]*w[ids][...,None]).sum(1)/w[ids].sum(1,keepdims=True)
    h=pooled@linear.T
    h-=h.mean(1,keepdims=True)
    h/=np.sqrt(np.mean(h*h,axis=1,keepdims=True))
    h-=h.mean(0)
    h/=np.sqrt((h*h).mean(0)+1e-6)
    return h/np.linalg.norm(h,axis=1,keepdims=True)


def updates(out,name,log):
    path=out/(name+'-updates.npy')
    assert digest(path)==log['log'] and digest(out/(name+'.pt'))==log['weights']
    x=np.load(path)
    assert x.shape==(log['steps'],9) and np.isfinite(x).all()
    np.testing.assert_allclose(x[:,2],x[:,4:8].mean(1)+.5*x[:,8],atol=1e-5)
    np.testing.assert_allclose(x[:,0],x[:,2]+x[:,3],atol=1e-5)
    stops=log['checks']
    short=max(stops[k]['token'] for k in ('2048','4096'))<.90
    assert log['steps']==(4096 if short else 8192)
    assert set(stops)=={str(j) for j in (0,512,2048,4096,8192) if j<=log['steps']}
    return short


def forecast(pred,target):
    assert pred.shape==target.shape==(8192,512)
    p,t=(x.astype(float).reshape(256,8,4,512) for x in (pred,target))
    scores=np.einsum('ngpd,nhpd->npgh',p,t[:,:,[1,0,3,2]])
    return win(scores)


def measure(a,tst,panels,view,expected):
    equal(a['ids'],tst)
    equal(a['donor'],np.roll(a['new'],1024,axis=0))
    assert a['target'].dtype==a['other'].dtype==np.float32
    close(a['target'],expected,1e-4)
    close(np.linalg.norm(a['target'],axis=1),np.ones(8192),1e-5)
    for name in ('old','donor','new'):
        ok=a[name]==tst
        interval(ok,view[name]['token'],'text')
        interval(ok.all(1),view[name]['exact'],'text')
    held=ok.all(1).astype(float)
    interval(forecast(a['pred'],a['other']),view['forecast'],'text')
    hits=forecast(a['pred'],a['target'])
    interval(hits,view['mentor_forecast'],'text')
    rows={}
    for j,d in panels.items():
        z=dict(key=a['key' if j=='f313' else 'key328'],keyvalid=a['keyvalid'],
               open16=a['open16' if j=='f313' else 'open328'])
        rows[j]=gallery(z,'key',view[j],d['ids'],d['pos'])
    vectors=a['key328'][:1536].reshape(2,768,-1).astype(float)-a['keyvalid'].mean(0,dtype=float)
    vectors/=np.linalg.norm(vectors,axis=2,keepdims=True)
    trace=recount(vectors@vectors.swapaxes(1,2),panels['f328'])
    close(trace,a['neighborhood'])
    for item,(local,pooled) in zip(('intact','neutral'),trace,strict=True):
        q=view['pool'][item]
        interval(local.reshape(48,16),q['local'])
        close(pooled.mean(),q['precision'])
        close(pooled.reshape(96,8).mean(0),q['classes'])
        close(local.reshape(96,8).mean(0),q['local_classes'])
    return rows,held,hits


def check_arm(k,arm,rows,held,hit):
    change=held[k]-held['Copy']
    interval(change,arm['change'],'text')
    interval(hit[k]-hit['Displaced'],arm['forecast'],'text')
    point=held[k].mean()>=.85 and change.mean()>=-.05-1e-12
    bounds=True
    for j in PANELS:
        panel=arm['tests'][j]
        v=rows[k][j]
        diffs={'neutral':v['intact']-v['neutral']}
        for ctrl,label in (('Copy','Copy'),('Displaced','Unpaired')):
            for field in ('intact','joint'):
                diffs[label+field]=v[field]-rows[ctrl][j][field]
        limits=[interval(data,panel['paired'][tag]) for tag,data in diffs.items()]
        checks=dict(score=v['intact'].mean()>=.25,joint=v['joint'].mean()>=.2,
                    directions=v['intact'].mean((0,2)).min()>.125,
                    breadth=(v['intact'].mean((0,1))>.125).sum()>=6,spread=v['spread']<=.05,
                    point=min(values.mean() for values in diffs.values())>0)
        assert checks==panel['checks'] and (min(limits)>0)==panel['bounds']
        old=v['intact']-rows['Sibling'][j]['intact']
        lower=interval(old,arm['earlier'][j])
        point=point and all(checks.values()) and old.mean()>0
        bounds=bounds and min(limits)>0 and lower>0
    decision='negative' if not point else ('success' if bounds else 'inconclusive')
    assert decision==arm['decision']
    return decision


def main(out,root):
    r=load(out/'verified.json')
    tst,earlier,panels,weights=sources(out,root,r)
    expected=mentor(tst,weights)
    assert set(r['training'])==set(NEW)
    rows,held,hits={},{},{}
    stopped=False
    target=None
    for k in ('Copy','Sibling',*NEW):
        path=out/(k+'.npz')
        assert digest(path)==r['raw'][k]
        with np.load(path) as f:
            a=dict(f)
        if k in NEW:
            stopped|=updates(out,k,r['training'][k])
        else:
            with np.load(earlier/(k+'.npz')) as f:
                for name in f.files:
                    equal(a[name],f[name])
        if target is None:
            target=a['target']
        equal(target,a['target'])
        rows[k],held[k],hits[k]=measure(a,tst,panels,r['views'][k],expected)
        print('F337 CPU recount',k,'retention',held[k].mean(),'mentor',hits[k].mean())
    decisions={k:check_arm(k,r['arms'][k],rows,held,hits) for k in ('Neighbor','Visible')}
    assert r['decision']==('negative' if stopped else decisions['Neighbor'])
    print('F337 teacher, schedule, outputs and paired comparisons passed',r['decision'],decisions)


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
