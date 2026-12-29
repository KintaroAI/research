"""F215. Test how the number, position and content of missing votes affect F210."""
from pathlib import Path
import sys

import numpy as np
import torch

import offset_attention as offset
import span_probe as src
from crossed_graph import digest, write

frozen, names=src.frozen, src.names
SPEC=frozen.HERE.parent/'tasks/00203-remote-votes.json'
TOPICS=('Zero','Recent','Middle','First','Mean')
MASKS={'Only1':(1,),'Only4':(4,),'Lower':(1,2,3)}
ARMS=tuple(a+b for a in TOPICS for b in ('Unit','Mass'))+tuple(MASKS)


def policy(a):
    if a in MASKS:
        return 'Mean',True,MASKS[a]
    if a not in ARMS:
        raise ValueError(a)
    return a[:-4],a.endswith('Mass'),(1,2,3,4)


def install(m,a):
    if a in ('Dense','Wide4'):
        return src.install(m,a)
    src.install(m,'Wide4')
    kind,mass,layers=policy(a)
    return offset.install(m,kind+('Log' if mass else ''),layers)


def bind(cache,archive,prior,recall,probe):
    assert frozen.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    meta,past,cases,pilot,report=src.bind(cache,archive,prior,recall)
    stored=frozen.load(probe/'verified.json')
    assert stored['setup']==digest(probe/'setup.json')
    base=frozen.load(probe/'setup.json')
    assert all(base[k]==v for k,v in meta.items())
    assert stored['summary']['choice']=='Wide4'
    meta['probe']=digest(probe/'verified.json')
    meta['spec_sha256']=digest(SPEC)
    meta['code'].update(frozen.sources('offset_attention','remote_votes'))
    return meta,stored,cases,pilot,report


def admission(archive,stored,cases,pilot,report):
    changes=[]
    count=0
    text=0
    for s in names.SEEDS:
        m=frozen.frozen(archive,s)
        for a in ('Dense','Wide4'):
            install(m,a)
            ref=stored['records'][str(s)][a]
            raw=names.probe.score(m,*cases)
            count+=int((src.pairs(raw)!=src.pairs(np.asarray(ref['scores']))).sum())
            loss=src.text_score(m,report,False)
            text=max(text,float(abs(np.array(loss['windows'])-ref['text']['windows']).max()))
        tokens=pilot[1].flatten(0,2).long().cuda()
        init=m(tokens)[:,:256]
        for a in ARMS:
            install(m,a)
            first=float((init-m(tokens)[:,:256]).abs().max())
            # This edit occurs after all four layers have excluded positions.
            late=tokens.clone()
            late[:,1041:]=(late[:,1041:]+167)%256
            future=float((m(late)[:,:1041]-m(tokens)[:,:1041]).abs().max())
            raw=names.probe.score(m,*pilot)
            audit=names.audit.log_scores(m,pilot[0],pilot[1].numpy(),False,'cuda')
            changes.append((first,future,float(abs(raw-audit).max())))
    spec=frozen.load(SPEC)
    items=[(count,1024),(text,128)]+[(v,len(changes)) for v in np.max(changes,0)]
    return [dict(metric=g['metric'],group=g['group'],value=float(v),count=n)
            for g,(v,n) in zip(spec['input']+spec['control']+spec['measurement'],items,strict=True)]


def summary(records):
    results={}
    draws=np.random.default_rng(215).integers(0,32,size=(5000,32))
    for s,items in records.items():
        def bpb(k):
            return items[k]['text']['bpb']
        def wins(k):
            return items[k]['medium']['both']
        spread=bpb('Wide4')-bpb('Dense')
        assert spread>.5
        recovered={a:(bpb('Wide4')-bpb(a))/spread for a in ARMS}
        def paired(other):
            x=np.array(items[other]['text']['windows'])-items['MeanMass']['text']['windows']
            ci=np.percentile(x[draws].mean(1),[2.5,97.5]).tolist()
            return dict(gain=float(x.mean()),ci=ci,passed=bool(x.mean()>=.005 and ci[0]>0))
        results[s]=dict(recovered=recovered,content=paired('ZeroMass'),mass=paired('MeanUnit'),
            passed=recovered['MeanMass']>=.9 and wins('MeanMass')>=.8*wins('Dense'),
            close=bpb('MeanMass')<=bpb('Dense')+.05)
    return dict(starts=results,decision='success' if all(v['passed'] for v in results.values()) else 'negative',
                mechanisms={k:all(v[k]['passed'] for v in results.values()) for k in ('mass','content')})


@torch.inference_mode()
def main(mode,out,cache,archive,prior,recall,probe):
    if not __debug__:
        raise RuntimeError('must keep checks enabled')
    meta,stored,cases,pilot,report=bind(cache,archive,prior,recall,probe)
    out.mkdir(exist_ok=True,parents=True)
    path=out/'setup.json'
    if mode=='preflight':
        obs=admission(archive,stored,cases,pilot,report)
        print(obs)
        write(path,dict(**meta,observations=obs))
        return
    assert mode in ('run','verify')
    assert all(frozen.load(path)[k]==v for k,v in meta.items())
    replay=mode=='verify'
    saved=frozen.load(out/'scores.json') if replay else None
    records={}
    rows,ids=cases
    for s in names.SEEDS:
        m=frozen.frozen(archive,s)
        results=records[str(s)]={k:stored['records'][str(s)][k] for k in ('Dense','Wide4')}
        for a in ARMS:
            install(m,a)
            text=src.text_score(m,report,replay)
            if replay:
                row=saved['records'][str(s)][a]
                raw=np.asarray(row['scores'])
                ref=names.audit.log_scores(m,rows,ids.numpy(),False,'cuda')
                np.testing.assert_allclose(raw,ref,atol=1e-6,rtol=0)
                for k in text:
                    np.testing.assert_allclose(text[k],row['text'][k],atol=1e-7,rtol=0)
                text=row['text']
            else:
                raw=names.probe.score(m,rows,ids)
            assert np.isfinite(raw).all()
            kind,mass,layers=policy(a)
            slots=offset.slots(kind+('Log' if mass else ''),8192,layers)
            item=dict(scores=raw.tolist(),medium=names.measure(raw[:128],rows[:128]),
                      far=names.measure(raw[128:],rows[128:]),text=text,slots=slots)
            results[a]=item
            print(s,a,item['medium']['both'],item['far']['both'],round(text['bpb'],6),flush=True)
    obj=dict(setup=digest(path),records=records,summary=summary(records))
    if replay:
        assert saved==obj
    write(out/('verified.json' if replay else 'scores.json'),obj)
    print(obj['summary'])


if __name__=='__main__':
    with names.normalized(capacity=2048):
        main(sys.argv[1],*map(Path,sys.argv[2:]))
