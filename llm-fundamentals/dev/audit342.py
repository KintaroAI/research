"""F342. Verify anonymous bank geometry, recompute all choices and recount clustered gains."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer

from audit257 import load,digest
from audit311 import overlap
from audit325 import canonical,prior_rows,equal_summary,overlap_doc
from audit329 import arrays,words,complete,probabilities
from audit333 import prior_rows_from_open
from story_corpus import BASE
from suffix_panel import VERIFIED
from recall_panel import F325
from wordindex_panel import F329,paths
from resume_panel import SPEC,HERE

eq=np.testing.assert_array_equal
FIXED=('First','Second','Third','Recent')


def qualify(out,data,cache):
    p=paths(data)
    prior_rows(data)
    cfg=load(p[257]/'setup.json')
    assert digest(cache/'manifest.json')==cfg['manifest']
    for name,h in cfg['artifacts'].items():
        assert digest(p[257]/name)==h
    for i,h in {**VERIFIED,325:F325,329:F329}.items():
        folder=p[i]
        assert digest(folder/'verified.json')==h
        result=load(folder/'verified.json')
        assert result==load(folder/'scores.json')
        assert digest(folder/'setup.json')==(result['training']['setup'] if i==258 else result['setup'])
        if i in (258,263,289):
            name,section={258:('terminal','training'),263:('Mean','updates'),289:('Both','training')}[i]
            item=result[section] if i==258 else result[section][name]
            assert digest(folder/(name+'.pt'))==item['weights']
        if i==301:
            assert digest(folder/'key-Both.npz')==result['raw']['key-Both']
        if i in (325,329):
            assert digest(folder/'source.json')==load(folder/'setup.json')['source']
            assert digest(folder/'rows.json')==load(folder/'source.json')['rows']
    f=p[257]
    assert digest(f/'train.bin')==load(f/'verified.json')['splits']['train']['sha']
    train=np.memmap(f/'train.bin',mode='r',dtype='<u2')
    meta=load(out/'source.json')
    assert digest(SPEC)==meta['spec'] and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for k,h in meta['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for k,ext in [('rows','.json'),('panel','.npz')]:
        assert digest(out/(k+ext))==meta[k]
    rows=load(out/'rows.json')
    docs={r['doc'] for r in rows}
    assert len(docs)==len(rows)==8704
    assert docs.isdisjoint(prior_rows_from_open(p))
    selection=load(p[235]/'setup.json')['selection']
    source={**selection['shards'],**selection['excluded']}
    jobs=[(f'data{i:02d}.json',source[f'data{i:02d}.json'],docs) for i in (*range(41),49)]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        assert sum(pool.map(overlap_doc,jobs))==0
    print('Distinct source documents',len(docs),flush=True)
    tok=Tokenizer.from_file(str(f/'tokenizer.json'))
    pieces=[bytes.fromhex(x) for x in load(f/'pieces.json')]
    x=arrays(out/'panel.npz')
    assert set(x)=={'windows','arrival','trials'}
    spans=x['windows']
    assert spans.shape==(8704,192) and spans.dtype==np.dtype('<u2') and spans.max()<10000
    grouped=defaultdict(list)
    last=('',-1)
    for i,row in enumerate(rows):
        assert last<(row['shard'],row['index'])
        last=(row['shard'],row['index'])
        grouped[row['shard']].append((i,row))
    for name,items in grouped.items():
        assert 41<=int(name[4:6])<=45
        assert digest(BASE/name)==source[name]
        records=load(BASE/name)
        for i,row in items:
            story=records[row['index']]['story'].strip()
            assert canonical(story)==row['doc']
            ids=tok.encode(story,add_special_tokens=False).ids
            cut=row['offset']
            assert cut>0 and cut+192<len(ids)
            eq(spans[i],ids[cut:cut+192])
            assert re.search(rb'\n[\t\r ]*\n',b''.join(pieces[t] for t in spans[i])) is None
        del records
    for part in (spans[:,:64].copy(),spans[:,64:160].copy()):
        assert len(set(map(bytes,part)))==8704 and not overlap(train,part).any()
    # The final 128-ID window includes the intact 96-ID query.
    print('No complete 64-ID record, 96-ID query or query plus targets in training',flush=True)
    eq(x['arrival'].ravel(),np.random.default_rng(3422).permutation(8704))
    rng=np.random.default_rng(3423)
    eq(x['trials'][:512],rng.permutation(512))
    eq(x['trials'][512:],rng.permutation(8192)+512)
    for ix in (x['trials'][:512],x['trials'][512:]):
        eq(np.bincount(ix%4),np.full(4,len(ix)//4))
        assert not np.array_equal(ix%4,np.arange(len(ix))%4)
    return dict(stories=len(docs),pilots=512,report=8192,training=len(train))


def exchange(trial):
    group=trial//4
    rng=np.random.default_rng(3425)
    pair=rng.permutation(len(trial)//4).reshape(-1,2)
    rows=np.stack([np.where(group==i)[0] for i in range(len(pair)*2)])
    first=rows[pair[:,0]]
    matched=rng.permuted(rows[pair[:,1]],axis=1)
    partner=np.zeros(len(trial),dtype='i8')
    for a,b in zip(first.ravel(),matched.ravel(),strict=True):
        assert group[a]!=group[b]
        partner[b]=a
        partner[a]=b
    eq(partner[partner],np.arange(len(trial)))
    return partner,np.column_stack((first,matched))


def learned(x,f301,trial):
    n=len(trial)
    with np.load(f301/'key-Both.npz') as source:
        def vectors(data,tag,k):
            v=data.view('<f2').astype('f8')
            assert np.max(abs(np.linalg.norm(v.reshape(-1,256),axis=1)-1))<.001
            center=source[tag+'val'].view('<f2').mean(0,dtype='f8')
            z=v.reshape(-1,k,512).mean(1)-center
            return z/np.linalg.norm(z,axis=1)[:,None]
        p=vectors(x['record'],'p',1)
        q=vectors(x['query'],'q',6)
    assert p.shape==q.shape==(n,512)
    selected=p.reshape(-1,4,512)[trial//4]
    cosine=(selected@q[:,:,None]).squeeze(-1)
    proj=np.random.default_rng(3252).standard_normal((512,384),dtype='f4').astype('f8')
    ps=(proj.T@p.T).T>=0
    qs=(proj.T@q.T).T>=0
    score=(ps.reshape(-1,4,384)[trial//4]==qs[:,None,:]).sum(-1)
    return cosine,score


def lexical(root,records,suffix,raw,other):
    n=len(suffix)
    vocab,_,kind=words(root)
    def trigrams(ids):
        x=b''.join(vocab[t] for t in ids).decode('utf8','replace').casefold()
        return set(zip(x,x[1:],x[2:]))
    q=[trigrams(v) for v in suffix]
    s=np.empty((n,4))
    swapped=np.empty_like(s)
    routes=np.empty((n,3),dtype='i8')
    candidates=np.array(sorted(kind))
    for i in range(n):
        latest={}
        observed=set(suffix[i])
        for j,x in enumerate(records[i]):
            grams=trigrams(x)
            own=q[i]
            donor=q[other[i]]
            s[i,j]=len(own&grams)/(len(own)+len(grams)-len(own&grams))
            swapped[i,j]=len(donor&grams)/(len(donor)+len(grams)-len(donor&grams))
            latest.update({t:j for k,t in enumerate(x[:-1]) if t in kind and t not in observed and complete(x,k,vocab)})
        # BF16 logits preserve the ordering of softmax probabilities and all ties.
        values=(raw[i].astype('u4')*65536).view('f4')
        assert np.isfinite(values).all()
        allowed=candidates[np.argsort(-values[candidates],kind='stable')]
        top=[]
        for t in allowed:
            if t not in observed:
                top.append(t)
                if len(top)==3:
                    break
        first=next((latest[t] for t in top if t in latest),None)
        best=min(latest,key=lambda k:(-values[k],k)) if latest else None
        routes[i]=latest.get(best,3),3 if first is None else first,int(first is not None)
    return s,swapped,routes


def verify_actions(out,p):
    src=arrays(out/'panel.npz')
    feature=arrays(out/'features.npz')
    signal=arrays(out/'signals.npz')
    actual=arrays(out/'choices.npz')
    arrival=src['arrival'][128:]
    trial=src['trials'][512:]-512
    n=len(trial)
    other,groups=exchange(trial)
    sequence=src['windows'][arrival.ravel()[trial]]
    records=src['windows'][arrival[trial//4],:64]
    suffix=sequence[:,64:160]
    truth=trial%4
    eq(records[np.arange(n),truth],sequence[:,:64])
    cosine,match=learned(feature,p[301],trial)
    np.testing.assert_allclose(signal['Float'],cosine,rtol=0,atol=1e-12)
    eq(signal['Sign'],match)
    tri,swapped,route=lexical(p[257],records,suffix,feature['forecast'],other)
    eq(signal['Trigram'],tri)
    eq(signal['Swap'],swapped)
    eq(signal['literal'],route)
    price=signal['price']
    assert price.shape==(n,4,96) and price.min()>=0 and np.isfinite(price).all()
    priority=np.random.default_rng(3424).permuted(np.tile(np.arange(4),(n,1)),axis=1)
    eq(priority,signal['tie'])
    winners=dict(Peak=route[:,0],Index=route[:,1])
    for k,v in dict(Trigram=tri,Swap=swapped,Float=cosine,Sign=match,Likelihood=-price.sum(-1)).items():
        winners[k]=np.array([min(range(4),key=lambda j:(-row[j],tie[j]))
                             for row,tie in zip(v,priority,strict=True)])
    for j,k in enumerate(FIXED):
        winners[k]=np.full(n,j)
    assert actual.keys()==winners.keys()
    for k,v in winners.items():
        eq(actual[k],v)
    return winners,truth,groups


def interval(delta,groups):
    center=delta[groups].sum(1)/8
    rng=np.random.default_rng(3426)
    sample=rng.integers(len(groups),size=(5000,len(groups)))
    estimates=center[sample].sum(1)/len(groups)
    return dict(estimate=delta.mean(),ci95=np.percentile(estimates,[2.5,97.5]))


def recount(out,actual,truth,groups,target):
    bank={k:arrays(out/('results-'+k+'.npz')) for k in (*FIXED,'Suffix')}
    n=len(truth)
    for data in bank.values():
        assert data['cost'].shape==data['pred'].shape==(n,32)
        assert data['cost'].min()>=0 and np.isfinite(data['cost']).all() and data['pred'].max()<10000
    costs=np.stack([bank[k]['cost'] for k in FIXED])
    arms={}
    found={}
    price={}
    for k,choice in {**actual,'Located':truth,'Suffix':None,'Random':None}.items():
        if k=='Random':
            price_row=costs.mean(0)
            hits=np.full(n,.25)
        elif k=='Suffix':
            price_row=bank['Suffix']['cost']
            hits=None
        else:
            hits=(choice==truth).astype('f8')
            price_row=costs[choice,np.arange(n)]
        price[k]=price_row.mean(1)
        rec=dict(bits=price_row.mean(),first=price_row[:,0].mean(),
                 position=[price_row[truth==j].mean() for j in range(4)])
        if hits is not None:
            found[k]=hits
            rec.update(found=hits.sum(),by_origin=[hits[truth==j].sum() for j in range(4)])
        arms[k]=rec
    delta={k:price[k]-price['Trigram'] for k in ('Recent','Suffix','Random','Swap')}
    delta.update(chance=found['Trigram']-.25,exchanged=found['Trigram']-found['Swap'])
    table={k:interval(v,groups) for k,v in delta.items()}
    state='success'
    for rec in table.values():
        if rec['estimate']<=0:
            state='negative'
        elif rec['ci95'][0]<=0 and state=='success':
            state='inconclusive'
    checks={}
    for k in ('Trigram','Sign','Float','Peak','Index','Likelihood','Swap','Random','Located','Suffix'):
        tests=dict(saved=interval(price['Recent']-price[k],groups))
        if k!='Suffix':
            tests['address_vs_trigram']=interval(found[k]-found['Trigram'],groups)
        checks[k]=tests
    for key,expected in [('arms',arms),('effects',table),('comparisons',checks)]:
        equal_summary(target[key],expected)
    assert state==target['decision']
    return state


def main(out,data,cache):
    header=load(out/'setup.json')
    result=load(out/'verified.json')
    assert result==load(out/'scores.json') and digest(out/'setup.json')==result['setup']
    assert header['source']==digest(out/'source.json') and header['spec_sha256']==digest(SPEC)
    for name,h in header['code'].items():
        assert digest(HERE/(name+'.py'))==h
    for name,h in result['raw'].items():
        assert digest(out/(name+'.npz'))==h
    timing=load(out/'timings.json')
    assert min(timing.values())>0 and np.isfinite(list(timing.values())).all()
    plan=load(SPEC)
    for gate,row in zip(plan['input']+plan['control']+plan['measurement'],header['observations'],strict=True):
        assert gate['group']==row['group'] and gate['metric']==row['metric']=='errors'
        assert gate['op']=='==' and gate['limit']==row['value']==0 and row['count']>=gate['min_count']
    pilot=header['pilot']
    assert pilot['recent']-pilot['located']>=.02 and pilot['suffix']>pilot['located']
    assert header['qualification']==qualify(out,data,cache)
    p=paths(data)
    assert header['frozen']==load(p[325]/'setup.json')['frozen']
    decisions,labels,groups=verify_actions(out,p)
    state=recount(out,decisions,labels,groups,result)
    print('F342 source, anonymization, selector and paired scores matched',state)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    main(*map(Path,sys.argv[1:]))
