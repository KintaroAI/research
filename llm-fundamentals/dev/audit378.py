"""F378. Independently recover source/recipient labels and recount the saved predictions."""
from pathlib import Path
import sys

import numpy as np
import torch

from tokenizers import Tokenizer
from audit363 import projected
from audit372 import headout
from subword_common import HERE,load,digest,fingerprint

SPEC=HERE.parent/'tasks/00366-subword-seller.json'
eq=np.testing.assert_array_equal
close=np.testing.assert_allclose
NAMES=('One','Two','Charge')
FROZEN=('F375','Content','Raw')
FIT=('Directed','Displaced','Initial')


def synthetic(tok,fields,obs):
    t=lambda w:tok.encode(' '+w).ids[0]
    templates=fields['meta']['templates']
    actors=set(fields['meta']['vocabulary'])
    objects={t(w) for w in 'cup kite box bag ring doll hat car'.split()}
    labels={}
    for row in templates.reshape(-1,8):
        core=[tok.decode([int(j)]).strip() for j in row if j>=0]
        inv=bool({'got','took'}.intersection(core))
        roles=[int(j) for j in row if j<0]
        assert roles==([-2,-1] if inv else [-1,-2])
        labels[tuple(j for j in row if j>=0)]=inv
    held=set(np.vstack([fields[k]['ids'] for k in NAMES]).ravel())
    assert held.isdisjoint(actors)
    allowed={t(w) for w in ('the','a','from','to')}|set(tok.encode('.').ids)
    for k in ('fit','pilot'):
        d=fields[k]
        x=d['ids'].reshape(-1,8)
        assert set(x.ravel())&held<=allowed
        a=np.isin(x,list(actors))
        assert (a.sum(1)==2).all()
        eq(x[a].shape,(2*len(x),))
        if k=='fit':
            train=set(x[a])
        else:
            assert train.isdisjoint(x[a]) and len(set(x[a]))<=512
        ok=x==fields[k+'-frozen']['read']
        assert obs[k+'-actor']==ok[a].mean()>=.98
        assert obs[k+'-complete']==ok.all(1).mean()>=.95
        values=[]
        for row,at in zip(x,a):
            u,v=row[at]
            inv=labels[tuple(row[~at])]
            item,=objects.intersection(row)
            values.append((v,u,item) if inv else (u,v,item))
        for i,(left,right) in enumerate(np.array(values).reshape(-1,2,256,3)):
            eq(left[::2],left[1::2][:,[1,0,2]])
            assert len(set(left[:,0]))==256
            eq(left,right[d['match'][i]])
            alt=right[d['displaced'][i]]
            flipped=alt[:,0]!=left[:,0]
            assert flipped.sum()==128 and (flipped[::2]==flipped[1::2]).all()
            eq(alt[flipped],left[flipped][:,[1,0,2]])
            eq(alt[~flipped],left[~flipped])


def wins(gap):
    return np.where(abs(gap)<=1e-9,.5,(gap>0).astype(float))


def fitted(fields,stats):
    h=fields['heads']
    x=fields['fit-frozen']['packet']
    close(x.mean(0,dtype=float),h['mean'],atol=1e-8)
    close(x.std(0,dtype=float),h['sd'],atol=1e-8)
    eq(h['Directed-log'][:,:2],h['Displaced-log'][:,:2])
    for arm in FIT:
        if arm!='Initial':
            log=h[arm+'-log']
            eq(np.sort(log[:,0].reshape(8,128)),np.tile(np.arange(128),(8,1)))
            close(log[:,1],.00015+.000675*(1+np.cos(np.pi*np.arange(1024)/1023)),atol=1e-14)
            assert (log[:,2]>=0).all()
        for name in (*NAMES,'pilot'):
            v=fields[name+'-frozen']['packet']
            close(h[arm+'-'+name],headout(h,arm,v),atol=2e-6)
    for arm in (*FIT,'Raw'):
        view=h[arm+'-pilot'] if arm!='Raw' else fields['pilot-frozen']['packet']
        x=view.astype(float).reshape(8,2,256,-1)
        x/=np.linalg.norm(x,axis=-1,keepdims=True)
        rows=[]
        for (q,c),ix in zip(x,fields['pilot']['match']):
            corr=c[ix]
            rows.extend(np.sum(q*(corr-corr[np.arange(256)^1]),axis=1))
        hit=wins(np.asarray(rows))
        assert stats[arm]==dict(rate=float(hit.mean()),ties=int((hit==.5).sum()),
                                paired=float((hit.reshape(-1,2).sum(1)==2).mean()))


def metric(k,d,h,mask):
    z=h[mask]
    both=lambda x:float((x.reshape(-1,2).sum(1)==2).mean())
    avg=lambda i:float(h[i&mask].mean())
    result=dict(rate=float(z.mean()),n=len(z),ties=int((z==.5).sum()),strict=both(z),
                movement=[avg(d['moved']==j) for j in (0,1)])
    if k=='One':
        return result
    form=d['q']//4%2
    inv=form!=d['r'][:,0]//4%2
    eq(inv,d['inverse'])
    m=d['q']//2%2!=d['r'][:,0]//2%2
    eq(m,d['moved'])
    side=[~inv,inv]
    pairs=[('gave','received'),('sold','bought'),('lent','borrowed')] if k=='Two' else [('charged','paid')]
    result.update(paired=[both(h[mask&i]) for i in side],direction=[avg(i) for i in side],
                  cross=[[avg(i&(m==j)) for j in (0,1)] for i in side],verbs={},forms={})
    for j,pair in enumerate(pairs):
        block=d['q']//512==j
        result['verbs'][pair[0]]=avg(block&inv)
        for i,w in enumerate(pair):
            result['forms'][w]=[avg(block&(form==i)&v) for v in side]
    return result


def methods(fields,k):
    v=fields[k+'-frozen']
    feat={a:fields['heads'][a+'-'+k] for a in FIT}
    feat.update(F375=v['Matched'],Raw=v['packet'],Content=v['key'])
    for arm,x in feat.items():
        y=x.astype(float)
        yield arm,y/np.linalg.norm(y,axis=-1,keepdims=True)


def panel(tok,fields,k,tables):
    d=fields[k]
    z=fields[k+'-frozen']
    tr=fields[k+'-scores']
    n=32 if k!='Two' else 96
    valid=(d['ids']==z['read']).reshape(n,-1).all(1)
    eq(valid,tr['keep'])
    assert valid.mean()>=(.9 if k=='Charge' else 1.)
    rows=d['q']
    opts=d['r']
    people=set(d['names'].ravel())
    if k=='Charge':
        for i,x in enumerate(d['ids']):
            tokens=tok.decode(x.tolist())[:-1].split()
            at=i//2%2
            if at:
                assert tokens.pop(0)=='Today'
            else:
                assert tokens.pop()=='today'
            p,v,q,prep,article,noun=tokens
            assert v==('charged','paid')[i//4%2] and prep=='for'
            assert article==('a','the')[i//8%2]
            assert noun==['ball','book','toy','bike'][i//128]
            seller=p if v=='charged' else q
            names=[tok.decode([int(j)]).strip() for j in d['names'][i//16%8]]
            assert sorted(names)==sorted([p,q]) and seller==names[i%2]
        eq(np.sort(d['ids'][opts[:,0]]),np.sort(d['ids'][opts[:,1]]))
        eq(rows%2,opts[np.arange(len(rows)),d['y']]%2)
    scores={}
    for arm in ('Mention','Preposition','Script'):
        answer=[]
        for x in z['read']:
            names=[i for i in x if i in people]
            text=tok.decode(x.tolist()).split()
            rev=(arm!='Mention' and 'from' in text) or (arm=='Script' and 'paid' in text)
            answer.append(names[-1 if rev else 0] if names else -1)
        x=np.array(answer,dtype=int)
        scores[arm]=((x[rows,None]==x[opts])&(x[rows,None]!=-1)).astype(float)
    for arm,x in methods(fields,k):
        scores[arm]=(x[rows,None]*x[opts]).sum(-1)
    assert set(scores)==set(tables)
    for arm,x in scores.items():
        close(x,tr[arm+'-scores'],rtol=0,atol=1e-12)
        hit=wins(x[np.arange(len(rows)),d['y']]-x[np.arange(len(rows)),1-d['y']])
        eq(hit,tr[arm+'-hit'])
        for part,take in (('eligible',valid[d['block']]),('full',np.ones(len(rows),bool))):
            assert metric(k,d,hit,take)==tables[arm][part]


def meaning(fields,s):
    d=fields['meaning']
    labels=d['y']
    r=d['r']
    q=d['q']
    good,bad=[r[np.arange(len(q)),y] for y in (labels,1-labels)]
    ids=fields['Two']['ids']
    eq(q//512,good//512)
    assert np.all(good//4%2!=q//4%2) and np.all((ids[good]!=ids[bad]).sum(1)==1)
    assert np.all(good//512!=bad//512)
    for arm,x in methods(fields,'Two'):
        h=wins(((x[good]-x[bad])*x[q]).sum(1))
        eq(h,fields['lexical'][arm])
        by={v:[float(h[(q//512==i)&(bad//512==j)].mean()) if j!=i else None for j in range(3)]
            for i,v in enumerate(('gave','sold','lent'))}
        assert s[arm]==dict(rate=float(h.mean()),ties=int((h==.5).sum()),by_distractor=by)


def audit(out,root):
    torch.set_num_threads(3)
    s=load(out/'scores.json')
    assert s==load(out/'verified.json') and s['setup']==digest(out/'setup.json')
    setup=load(out/'setup.json')
    assert setup['spec_sha256']==digest(SPEC) and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for k,h in setup['code'].items():
        assert digest(HERE/(k+'.py'))==h
    fields={}
    for k,h in s['raw'].items():
        path=out/(k+'.npz')
        assert digest(path)==h
        with np.load(path) as z:
            fields[k]=dict(z)
        assert all(np.isfinite(x).all() for x in fields[k].values())
    for group,suffix in (('inputs',''),('checks','-frozen')):
        for k,hs in setup[group].items():
            assert {a:fingerprint(x) for a,x in fields[k+suffix].items()}==hs
    f=root/'exp_00377/001_handoff'
    assert digest(f/'verified.json')==setup['f377']
    for k in NAMES:
        z=fields[k+'-frozen']
        projected(root,'Paired',dict(Message=z['raw'],Key=z['key']))
        if k!='Charge':
            for kind,arrays in (('texts',fields[k]),('packets',z)):
                name=k+'-'+kind
                path=f/(name+'.npz')
                assert digest(path)==load(f/'verified.json')['raw'][name]
                with np.load(path) as data:
                    for field,x in arrays.items():
                        eq(x,data[field],strict=True)
    tok=Tokenizer.from_file(str(root/'exp_00257/001_corpus/tokenizer.json'))
    synthetic(tok,fields,{o['group']:o['value'] for o in setup['observations']})
    fitted(fields,s['pilots'])
    print('Independent checks of 69,632 generated children, labels and pilot complete',flush=True)
    if s['pilots']['Directed']['rate']<.85:
        assert s['decision']=='inconclusive' and not s['views'] and not s['meaning']
        return
    for k in NAMES:
        panel(tok,fields,k,s['views'][k])
    meaning(fields,s['meaning'])
    ok=s['views']['One']['Directed']['eligible']['rate']>=.8
    assert s['result']['single']==ok
    for k in ('Two','Charge'):
        a,b=[s['views'][k][arm]['eligible'] for arm in ('Directed','Displaced')]
        lead=a['direction'][1]-b['direction'][1]
        g=dict(directions=min(a['direction'])>=.7,cross=min(np.ravel(a['cross']))>=.6,
               lead=lead>=.1-1e-12,verbs=min(a['verbs'].values())>=.55)
        assert s['result']['panels'][k]==dict(gates=g,lead=lead,passed=all(g.values()))
        ok=ok and all(g.values())
    assert s['decision']==s['result']['decision']==('success' if ok else 'negative')
    print('F378 CPU recount passed')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
