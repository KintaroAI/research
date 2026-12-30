"""F329. Separate source, geometry, action and uncertainty recount from archived arrays."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer

from audit257 import load,digest
from audit311 import overlap
from audit325 import canonical,overlap_doc,prior_rows,equal_summary
from story_corpus import BASE
from recall_panel import F325,HERE,SPEC,paths
from suffix_panel import VERIFIED

eq=np.testing.assert_array_equal
FIXED=('First','Middle','Recent')
CONTROLS=(*FIXED,'Random','Count','Capital','FirstCap','Frequency','Rarity','Intro','Trigram','Swap')


def arrays(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def words(root):
    vocab=[bytes.fromhex(z) for z in load(root/'pieces.json')]
    freq=load(root/'verified.json')['splits']['train']['frequencies']
    blocked=set(sorted(range(len(freq)),key=lambda i:(-freq[i],i))[:100])
    kinds={}
    for i,b in enumerate(vocab):
        if i in blocked:
            continue
        s=b[1:] if b.startswith(b' ') else b
        if len(s)>=3 and s.isalpha() and s[1:].islower():
            kinds[i]=int(s[:1].isupper())+1
    return vocab,freq,kinds


def complete(ids,i,vocab):
    def separated(b):
        return b!=b'_' and not b.isalnum()
    before=(vocab[ids[i]].startswith(b' ') or i>0 and separated(vocab[ids[i-1]][-1:]))
    after=(i+1==len(ids) or separated(vocab[ids[i+1]][:1]))
    return before and after


def locations(history,vocab,kinds):
    count=Counter(history)
    return [i for i,k in enumerate(history[:192])
            if k in kinds and count[k]==1 and complete(history,i,vocab)]


def inspect_example(story,row,h,target,tok,vocab,kinds):
    ids=tok.encode(story,add_special_tokens=False).ids
    i=row['target']
    assert i>=289 and ids[i]==target and kinds[target]==row['kind']
    assert complete(ids,i,vocab)
    eq(ids[i-288:i],h)
    text=b''.join(vocab[k] for k in h)
    assert re.search(rb'\n[\t\r ]*\n',text) is None
    pos=int(row['cue'])
    assert np.flatnonzero(h==target).tolist()==[pos]
    assert 0<=pos<192 and 287-pos==row['gap']
    candidates=locations(h,vocab,kinds)
    assert pos in candidates and {p//64 for p in candidates}=={0,1,2}
    # Confirm that even the within-story choice of cut could not favor later cases.
    for j in range(289,i):
        label=ids[j]
        if label not in kinds or not complete(ids,j,vocab):
            continue
        prior=ids[j-288:j]
        if prior.count(label)!=1 or label not in prior[:192]:
            continue
        if re.search(rb'\n[\t\r ]*\n',b''.join(vocab[k] for k in prior)):
            continue
        options=locations(prior,vocab,kinds)
        assert prior.index(label) not in options or len({p//64 for p in options})<3
    return h[(pos//64)*64:(pos//64+1)*64]


def qualify(out,data,cache):
    records=load(out/'rows.json')
    meta=load(out/'source.json')
    assert len(records)==864
    for src,h in meta['code'].items():
        assert digest(HERE/(src+'.py'))==h
    assert digest(SPEC)==meta['spec'] and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    assert digest(out/'panel.npz')==meta['panel'] and digest(out/'rows.json')==meta['rows']
    x=arrays(out/'panel.npz')
    assert x['history'].shape==(864,288) and x['target'].shape==(864,)
    assert set(x)=={'history','target'}
    assert all(a.dtype==np.dtype('<u2') and a.max()<10000 for a in x.values())
    p=paths(data)
    for j,sha in [(257,VERIFIED[257]),(258,VERIFIED[258]),(325,F325)]:
        ref=load(p[j]/'verified.json')
        assert digest(p[j]/'verified.json')==sha and ref==load(p[j]/'scores.json')
        assert digest(p[j]/'setup.json')==(ref['training']['setup'] if j==258 else ref['setup'])
    assert digest(p[258]/'terminal.pt')==load(p[258]/'verified.json')['training']['weights']
    cfg=load(p[257]/'setup.json')
    assert cfg['manifest']==digest(cache/'manifest.json')
    for file,sha in cfg['artifacts'].items():
        assert digest(p[257]/file)==sha
    corpus=p[257]/'train.bin'
    assert digest(corpus)==load(p[257]/'verified.json')['splits']['train']['sha']
    old=p[325]
    setup=load(old/'setup.json')
    assert setup['source']==digest(old/'source.json')
    for key,ext in [('rows','.json'),('panel','.npz')]:
        assert digest(old/(key+ext))==load(old/'source.json')[key]
    for name,sha in ref['raw'].items():
        assert digest(old/(name+'.npz'))==sha
    prior=prior_rows(data)
    earlier=load(old/'rows.json')
    assert len(earlier['text'])==2112 and len(earlier['names'])==408
    for row in earlier['text']+earlier['names']:
        prior.append(row)
        if row.get('filler'):
            prior.append(row['filler'])
    used={r['doc'] for r in records}
    assert len(used)==864 and used.isdisjoint({r['doc'] for r in prior})
    origin=load(p[235]/'setup.json')['selection']
    source={**origin['shards'],**origin['excluded']}
    jobs=[(f'data{i:02d}.json',source[f'data{i:02d}.json'],used) for i in (*range(36),49)]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        assert sum(pool.map(overlap_doc,jobs))==0
    print('All 864 sources disjoint from previous cohorts')
    by_name=defaultdict(list)
    cap=meta['cap']
    assert 0<=cap<=144 and cap%18==0
    for i,row in enumerate(records):
        band=i//288
        assert row['cue']//64==2-band
        slot=i%288
        count=288-cap
        assert row['kind']==1+int(slot>=count)
        assert row['pilot']==(slot<count//9 if slot<count else slot-count<cap//9)
        by_name[row['shard']].append((i,row))
    vocab,_,kinds=words(p[257])
    tok=Tokenizer.from_file(str(p[257]/'tokenizer.json'))
    passages=[]
    for name,batch in by_name.items():
        assert 36<=int(name[4:6])<=45
        assert digest(BASE/name)==source[name]
        stories=load(BASE/name)
        for j,r in batch:
            text=stories[r['index']]['story'].strip()
            assert canonical(text)==r['doc']
            passages.append(inspect_example(text,r,x['history'][j],x['target'][j],tok,vocab,kinds))
        del stories
    queries=x['history'][:,192:].copy()
    assert len(set(map(bytes,queries)))==864
    train=np.memmap(corpus,mode='r',dtype='<u2')
    assert not overlap(train,np.stack(passages)).any() and not overlap(train,queries).any()
    print('All blocks and queries absent from training')
    counts=np.bincount([(r['gap']-96)//64 for r in records])
    return dict(counts=counts.tolist(),caps_per_band=cap,ids=len(train),distinct=len(used))


def transfer_panel(prev):
    src=arrays(prev/'panel.npz')
    text=np.vstack([m[32:] for m in np.split(src['text'],2)])
    names=np.vstack([m[8:] for m in np.split(src['context'],3)])
    labels=np.vstack([m[8:] for m in np.split(src['answers'],3)])
    assert names.shape==(384,2,288) and labels.shape==(384,2)
    assert text.shape==(2048,320)
    eq((names[:,0]!=names[:,1]).sum(1),np.ones(384))
    return (np.vstack([text[:,:288],names.reshape(-1,288)]),text[:,288:],labels,
            np.argmax(names[:,0]!=names[:,1],axis=1))


def probabilities(raw):
    assert raw.dtype==np.dtype('<u2') and raw.shape[-1]==10000
    vals=(raw.astype('<u4')*65536).view('<f4').astype('f8')
    assert np.isfinite(vals).all()
    z=np.exp(vals-vals.max(-1,keepdims=True))
    return z/z.sum(-1,keepdims=True)


def query_pairs(suffix,vocab):
    def cls(row):
        z=b''.join(vocab[t] for t in row).rstrip()
        return 0 if z.endswith((b'.',b'!',b'?')) else (1 if z.endswith((b',',b':',b';')) else 2)
    keys=list(map(cls,suffix))
    rank=np.random.default_rng(3292).permutation(len(keys))
    order=sorted(range(len(keys)),key=lambda i:(keys[i],rank[i]))
    swap=np.zeros(len(keys),dtype='i8')
    for a,b in zip(order[::2],order[1::2],strict=True):
        swap[a]=b
        swap[b]=a
    return np.array(keys),np.array(order).reshape(-1,2),swap


def actions(out,root,history,raw,transfer=False):
    prefix='transfer-' if transfer else ''
    signals=arrays(out/(prefix+'signals.npz'))
    addr=arrays(out/(prefix+'choices.npz'))
    available={*FIXED,'Intro','Trigram','Capital','Count','Rarity','Frequency','FirstCap','Mass','Peak'}
    pieces,freq,kinds=words(root)
    n=len(history)
    assert raw.shape==(n,10000)
    priorities=np.random.default_rng(3291).permuted(np.tile(np.arange(3),(2432 if transfer else n,1)),axis=1)
    if transfer:
        available.update(('Start','Start2','Guard'))
        eq(raw[2048::2],raw[2049::2])
        priorities=np.vstack([priorities[:2048],priorities[2048:].repeat(2,axis=0)])
        pairs=None
    else:
        available.add('Swap')
        kinds_q,pairs,swap=query_pairs(history[:,192:],pieces)
        eq(kinds_q,signals['classes'])
        eq(pairs,signals['pairs'])
        eq(swap,signals['switch'])
    eq(priorities,signals['tie'])
    assert set(addr)==available
    assert all(v.shape==(n,) and 0<=v.min() and v.max()<3 for v in addr.values())
    def trigrams(chunks):
        s=b''.join(chunks).decode('utf8','replace').casefold()
        return set(zip(s,s[1:],s[2:]))
    prob=probabilities(raw)
    features={k:np.empty((n,3)) for k in ('Mass','Peak','Frequency','Rarity','Count','Capital','Trigram')}
    if not transfer:
        features['Swap']=np.empty((n,3))
    checks=np.zeros((n,192),dtype=bool)
    vocab_total=sum(freq)+len(freq)
    for i,row in enumerate(history):
        candidates=locations(row,pieces,kinds)
        checks[i,candidates]=True
        first=next((j//64 for j in candidates if kinds[row[j]]==2),2)
        assert first==addr['FirstCap'][i]
        words_here=[pieces[k] for k in row]
        whole=b''.join(words_here)
        def at(offset):
            for j,b in enumerate(words_here):
                offset-=len(b)
                if offset<0:
                    return j
            return 288
        intro=2
        for match in re.finditer(rb'(?i)\b(?:named|called)\s+([a-z]+)\b',whole):
            intro=min(2,at(match.start(1))//64)
        assert addr['Intro'][i]==intro
        if transfer:
            start=288
            for blank in re.finditer(rb'\n[\r\t ]*\n',whole):
                start=at(blank.end())
            assert addr['Start'][i]==min(2,start//64) and addr['Start2'][i]==min(2,(start+2)//64)
        suffix=trigrams(words_here[192:])
        for j,name in enumerate(FIXED):
            assert addr[name][i]==j
            ids=[int(row[idx]) for idx in candidates if idx//64==j]
            assert transfer or ids
            selected=[prob[i,k] for k in ids]
            features['Mass'][i,j]=math.fsum(selected)
            features['Peak'][i,j]=max(selected,default=0)
            features['Capital'][i,j]=sum(kinds[k]==2 for k in ids)
            features['Count'][i,j]=len(ids)
            features['Frequency'][i,j]=sum(freq[k] for k in ids)
            features['Rarity'][i,j]=math.fsum(math.log2(vocab_total/(freq[k]+1)) for k in ids)
            text=trigrams(words_here[64*j:64*j+64])
            features['Trigram'][i,j]=len(text&suffix)/(len(text)+len(suffix)-len(text&suffix))
            if not transfer:
                features['Swap'][i,j]=math.fsum(prob[swap[i],k] for k in ids)
    eq(checks,signals['mask'].reshape(n,192))
    for k,v in features.items():
        np.testing.assert_allclose(signals[k],v,rtol=1e-13,atol=1e-13)
        selected=[min(range(3),key=lambda j:(-x[j],p[j])) for x,p in zip(signals[k],priorities,strict=True)]
        eq(addr[k],selected)
    return addr,checks,pairs


def intervals(x,indices):
    return dict(estimate=float(x.mean()),ci95=np.percentile(x[indices].mean(1),[2.5,97.5]))


def primary(out,history,targets,truth,types,fcast,actions,pairs):
    logs=arrays(out/'reader.npz')
    saved=arrays(out/'costs.npz')
    n=len(truth)
    assert logs['fixed'].shape==(n,3,10000) and logs['full'].shape==(n,10000)
    row=np.arange(n)
    def bits(a):
        return -np.log(probabilities(a)[row,targets])/math.log(2)
    full=bits(logs['full'])
    short=bits(fcast)
    cost=np.array([bits(y) for y in logs['fixed'].transpose(1,0,2)]).T
    equal_summary(saved,dict(full=full,suffix=short,fixed=cost))
    readouts={k:dict(bits=cost[row,addr],address=(truth==addr).astype('f8')) for k,addr in actions.items()}
    readouts.update(Random=dict(bits=cost.sum(1)/3,address=np.full(n,1/3)),
                    Located=dict(bits=cost[row,truth],address=np.ones(n)),
                    Full=dict(bits=full),Suffix=dict(bits=short))
    groups={'all':np.ones(n,bool),'near':truth==2,'middle':truth==1,'far':truth==0,
            'lower':types==1,'capital':types==2}
    stats={k:{arm:{metric:v[ix].mean() for metric,v in d.items()} for arm,d in readouts.items()}
           for k,ix in groups.items() if ix.any()}
    results={}
    status='success'
    draw=np.random.default_rng(3293).integers(n//2,size=(5000,n//2))
    for ref in CONTROLS:
        table={}
        for metric in ('address','bits'):
            mean=readouts['Mass'][metric]-readouts[ref][metric]
            if metric=='bits':
                mean=-mean
            pair_delta=(mean[pairs[:,0]]+mean[pairs[:,1]])*.5
            table[metric]=rec=intervals(pair_delta,draw)
            if mean.mean()<=0:
                status='negative'
            elif rec['ci95'][0]<=0 and status=='success':
                status='inconclusive'
        results[ref]=table
    cl=arrays(out/'signals.npz')['classes']
    cross=sum(int(cl[left]!=cl[right]) for left,right in pairs)
    return dict(arms=stats,counts={k:int(x.sum()) for k,x in groups.items()},
                vs_controls=results,decision=status,cross_class=cross)


def transfer(old,history,targets,labels,cue,actions,masks):
    prior=load(old/'verified.json')['arms']
    seeds=arrays(old/'addresses.npz')
    eq(actions['Guard'],seeds['Guard'])
    sources=[arrays(old/('results-'+k+'.npz')) for k in FIXED]
    for j,x in enumerate(sources):
        eq(x['ids'][:,:64],history[:,64*j:64*j+64])
        eq(x['ids'][:,64:],history[:,192:])
    def stack(key):
        return np.stack([d[key] for d in sources],axis=0)
    bank=stack('names').reshape(3,768,2)
    price=stack('cost')
    pred=stack('pred')
    assert price.shape==(3,2048,32)
    views={}
    metrics={}
    for arm,pick in actions.items():
        loc=pick[2048:].reshape(384,2)
        score=bank[pick[2048:],np.arange(768)].reshape(384,2,2)
        wins=(score[:,0,0]>score[:,0,1])&(score[:,1,1]>score[:,1,0])
        unchanged=loc[:,0]==loc[:,1]
        found=(loc[:,0]==cue//64)&unchanged
        assert not (wins&unchanged&~found).any()
        values=dict(wins=wins.sum(),stable_wins=(wins&found).sum(),located=found.sum(),
                    by_gap_location=found.reshape(3,128).mean(1),by_gap=wins.reshape(3,128).mean(1),
                    changed=(~unchanged).sum(),older_fraction=(loc!=2).mean())
        item=dict(wins=wins.astype('f8'),stable=(wins&found).astype('f8'))
        for group,ix in zip(('natural','unrelated'),np.split(np.arange(2048),2),strict=True):
            c=price[pick[ix],ix]
            accuracy=(pred[pick[ix],ix]==targets[ix]).mean()
            values[group]=dict(bits=c.mean(),accuracy=accuracy,first=c[:,0].mean(),
                               older_fraction=(pick[ix]!=2).mean())
            item[group]=-c.mean(-1)
        views[arm]=values
        metrics[arm]=item
    for k in [*FIXED,'Guard','Intro']:
        equal_summary(views[k],prior[k])
    views['Random']=prior['Random']
    diff={}
    for k,entry in metrics['Mass'].items():
        x=entry-metrics['Recent'][k]
        rng=np.random.default_rng(3254)
        if len(x)==384:
            draws=rng.integers(128,size=(5000,3,128))+np.array([0,128,256])[None,:,None]
            draws=draws.reshape(5000,384)
        else:
            draws=rng.integers(1024,size=(5000,1024))
        diff[k]=intervals(x,draws)
    counts=Counter(eligible=0,same_id=0,exact=0)
    for i,c in enumerate(cue):
        row=2048+2*i
        ok=all(masks[row:row+2,c])
        same=all(history[row:row+2,c]==labels[i])
        counts.update(dict(eligible=int(ok),same_id=int(same),exact=int(ok and same)))
    return dict(arms=views,vs_recent=diff,coverage=dict(counts))


def main(out,data,cache):
    setup=load(out/'setup.json')
    scores=load(out/'scores.json')
    assert scores==load(out/'verified.json') and scores['setup']==digest(out/'setup.json')
    assert setup['source']==digest(out/'source.json') and setup['spec_sha256']==digest(SPEC)
    for k,h in setup['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for k,h in scores['raw'].items():
        assert digest(out/(k+'.npz'))==h
    assert all(np.isfinite(t) and t>0 for t in load(out/'timings.json').values())
    spec=load(SPEC)
    for row,gate in zip(setup['observations'],spec['input']+spec['control']+spec['measurement'],strict=True):
        assert gate['group']==row['group'] and gate['metric']==row['metric']=='errors'
        assert gate['op']=='==' and row['value']==0==gate['limit'] and row['count']>=gate['min_count']
    assert min(setup['located_gain'])>=.1
    assert qualify(out,data,cache)==setup['eligibility']
    refs=paths(data)
    assert setup['frozen']==load(refs[325]/'setup.json')['frozen'][0]
    rows=load(out/'rows.json')
    packet=arrays(out/'panel.npz')
    examples=[i for i,r in enumerate(rows) if not r['pilot']]
    h=packet['history'][examples]
    target=packet['target'][examples]
    truth=np.array([np.flatnonzero(a==b).item()//64 for a,b in zip(h,target,strict=True)])
    labels=np.array([rows[i]['kind'] for i in examples])
    f=arrays(out/'forecast.npz')
    choices,_,pairs=actions(out,refs[257],h,f['interior'])
    replay=primary(out,h,target,truth,labels,f['interior'],choices,pairs)
    equal_summary(scores['primary'],replay)
    assert scores['decision']==replay['decision']
    old=transfer_panel(refs[325])
    act,m,_=actions(out,refs[257],old[0],f['transfer'],True)
    moved=transfer(refs[325],*old,act,m)
    equal_summary(scores['transfer'],moved)
    print('F329 source, selectors, metrics, intervals and transfer matched:',scores['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    main(*map(Path,sys.argv[1:]))
