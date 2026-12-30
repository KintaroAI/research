"""F333. CPU audit from documents, archived logits and fixed exact payload scores."""
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer

from audit257 import load,digest
from audit311 import overlap
from audit325 import prior_rows,canonical,equal_summary
from audit329 import words,arrays,complete,transfer_panel
from story_corpus import BASE
from suffix_panel import VERIFIED
from recall_panel import F325
from wordindex_panel import HERE,SPEC,F329,paths

eq=np.testing.assert_array_equal
SIZES=(1,2,4,8,16,32)


def _init(owned,tok):
    global blocked,tokenizer
    blocked=owned
    tokenizer=Tokenizer.from_file(tok)


def count_old(job):
    name,h=job
    data=(BASE/name).read_bytes()
    assert sha256(data).hexdigest()==h
    return sum(canonical(d['story']) in blocked for d in json.loads(data))


def documents(batches):
    result=[]
    for crop,stories in batches:
        text='\n\n'.join(stories)
        z=tokenizer.encode(text,add_special_tokens=False)
        full=z.ids
        assert len(full)>=2848
        starts=[]
        chars=0
        for s in stories:
            token=z.char_to_token(chars)
            assert token is not None
            starts.append(token-crop)
            chars+=len(s)+2
        assert starts[-1]+crop<=2849
        previous_end=starts[-1]+crop-2
        assert previous_end<2848
        loc=[starts[bisect_right(starts,2144+64*j)-1] for j in range(8)]
        result.append((np.array(full[crop:crop+2593],dtype='<u2'),loc))
    return result


def check_sources(rows,p,ids,origin):
    assert len(rows)==10240
    seen={v[2] for r in rows for v in r['docs']}
    assert len(seen)==sum(len(row['docs']) for row in rows)
    prior=prior_rows_from_open(p)
    assert not seen.intersection(prior)
    selection=load(p[235]/'setup.json')['selection']
    expected={**selection['shards'],**selection['excluded']}
    files=sorted({v[0] for r in rows for v in r['docs']})
    assert all(39<=int(k[4:6])<=45 for k in files)
    old=[(f'data{i:02d}.json',expected[f'data{i:02d}.json']) for i in (*range(39),49)]
    rng=np.random.default_rng(3331)
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=_init,
                             initargs=(seen,str(p[257]/'tokenizer.json'))) as pool:
        assert sum(pool.map(count_old,old))==0
        print('No earlier canonical match among',len(seen),'chosen stories',flush=True)
        source={}
        for k in files:
            assert digest(BASE/k)==expected[k]
            source[k]=[s['story'].strip() for s in load(BASE/k)]
        previous=('',-1)
        full=[]
        for r in rows:
            crop=r['cut']
            assert crop==int(rng.integers(256))
            docs=[]
            for name,line,doc in r['docs']:
                assert previous<(name,line)
                previous=(name,line)
                story=source[name][line]
                assert canonical(story)==doc
                docs.append(story)
            full.append((crop,docs))
        jobs=[full[j:j+128] for j in range(0,len(rows),128)]
        for j,out in enumerate(pool.map(documents,jobs)):
            idx=slice(j*128,j*128+len(out))
            eq(ids[idx],np.asarray([e[0] for e in out]))
            eq(origin[idx],np.asarray([e[1] for e in out]))
    return len(seen)


def prior_rows_from_open(p):
    inputs=[]
    for key in (228,235,242):
        src=load(p[key]/'setup.json')
        inputs.extend(x['doc'] for x in src['rows']+src['pilot'])
    prev=load(p[325]/'rows.json')
    for row in prev['text']+prev['names']:
        inputs.append(row['doc'])
        if row.get('filler'):
            inputs.append(row['filler']['doc'])
    inputs.extend(x['doc'] for x in load(p[329]/'rows.json'))
    return set(inputs)


def qualify(out,data,cache):
    p=paths(data)
    prior_rows(data)
    for i,h in [(257,VERIFIED[257]),(258,VERIFIED[258]),(325,F325),(329,F329)]:
        result=load(p[i]/'verified.json')
        assert digest(p[i]/'verified.json')==h and result==load(p[i]/'scores.json')
        assert digest(p[i]/'setup.json')==(result['training']['setup'] if i==258 else result['setup'])
        if i==258:
            assert digest(p[i]/'terminal.pt')==result['training']['weights']
        if i in (325,329):
            for name,v in result['raw'].items():
                assert digest(p[i]/(name+'.npz'))==v
            assert digest(p[i]/'source.json')==load(p[i]/'setup.json')['source']
            assert digest(p[i]/'rows.json')==load(p[i]/'source.json')['rows']
            assert digest(p[i]/'panel.npz')==load(p[i]/'source.json')['panel']
    cfg=load(p[257]/'setup.json')
    assert digest(cache/'manifest.json')==cfg['manifest']
    for name,v in cfg['artifacts'].items():
        assert digest(p[257]/name)==v
    assert digest(p[257]/'train.bin')==load(p[257]/'verified.json')['splits']['train']['sha']
    source=load(out/'source.json')
    assert digest(SPEC)==source['spec'] and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for k,v in source['code'].items():
        assert digest(HERE/(k+'.py'))==v
    assert digest(out/'rows.json')==source['rows'] and digest(out/'panel.npz')==source['panel']
    rows=load(out/'rows.json')
    panel=arrays(out/'panel.npz')
    assert set(panel)=={'ids','origins','hits'}
    ids=panel['ids']
    assert ids.shape==(10240,2593) and ids.dtype==np.dtype('<u2') and ids.max()<10000
    origin=panel['origins']
    assert origin.shape==panel['hits'].shape==(10240,8)
    docs=check_sources(rows,p,ids,origin)
    assert source['counts']['chosen']==docs
    print('All windows, cuts, boundaries and source ID sequences reproduced',flush=True)
    suffix=np.stack([ids[:,j-96:j] for j in range(2144,2593,64)],axis=1)
    train=np.memmap(p[257]/'train.bin',dtype='<u2',mode='r')
    hits=overlap(train,suffix.reshape(-1,96)).reshape(-1,8)
    eq(hits,panel['hits'])
    print('Training hits',hits.sum(),flush=True)
    return dict(stories=docs,pilot_hits=int(hits[:2048].sum()),report_hits=int(hits[2048:].sum()))


def sequence_end(history,chunks):
    """Locate an observed blank line by bytes rather than using document tags."""
    ids=np.full(len(history),-1,dtype='i8')
    for i,h in enumerate(history):
        data=[chunks[k] for k in h]
        found=re.findall(rb'\n[ \t\r]*\n',b''.join(data))
        if found:
            raw=b''.join(data)
            end=max(m.end() for m in re.finditer(rb'\n[ \t\r]*\n',raw))
            ids[i]=np.count_nonzero(np.cumsum([len(k) for k in data])<=end)
    return ids


def vocab_masks(root):
    vocab,_,cases=words(root)
    def isword(b):
        return b==b'_' or b.isalnum()
    return (vocab,np.array([cases.get(i,0) for i in range(10000)]),
            np.array([t.startswith(b' ') for t in vocab]),
            np.array([not isword(t[:1]) for t in vocab]),np.array([not isword(t[-1:]) for t in vocab]))


def owners(h,masks):
    """Derive last and penultimate valid occurrences independently by stable sort."""
    vocab,case,space,left,right=masks
    old=h[:,:-96]
    n,m=old.shape
    ok=space[old].copy()
    ok[:,1:]|=right[old[:,:-1]]
    ok[:,::64]=space[old[:,::64]]
    ok&=left[h[:,1:m+1]]&(case[old]>0)
    ids=np.where(ok,old,10000)
    rank=np.argsort(ids,axis=1,kind='stable')
    words_sorted=np.take_along_axis(ids,rank,axis=1)
    final=words_sorted<10000
    final[:,:-1]&=words_sorted[:,:-1]!=words_sorted[:,1:]
    i,j=np.nonzero(final)
    last=np.full((n,10000),-1,dtype='i2')
    prev=last.copy()
    k=words_sorted[i,j]
    last[i,k]=rank[i,j]
    prev[i,k]=np.where((j>0)&(words_sorted[i,j-1]==k),rank[i,j-1],-1)
    valid=np.broadcast_to(case>0,last.shape).copy()
    valid[np.arange(n)[:,None],h[:,m:]]=False
    return last,prev,valid


def unpack(raw):
    v=(raw.astype('<u4')*65536).view('<f4').astype('f8')
    assert np.isfinite(v).all()
    v=np.exp(v-np.max(v,axis=1,keepdims=True))
    return v/v.sum(1,keepdims=True)


def check_batch(h,raw,other,masks,sizes,actions,signals):
    vocab,case,*_=masks
    n=len(h)
    m=h.shape[1]-96
    blank=sequence_end(h,vocab)
    eq(blank,signals['blank'])
    a,b,visible=owners(h,masks)
    row=np.arange(n)
    score=unpack(raw)*visible
    swapped=unpack(other)*visible
    k=max(sizes)
    top=1+(k-1).bit_length()
    order=np.argsort(-score,axis=1,kind='stable')[:,:top+1]
    flip=np.argsort(-swapped,axis=1,kind='stable')[:,:top]
    values=score[row[:,None],order]
    loc=a[row[:,None],order[:,:top]]
    alt=a[row[:,None],flip]
    eq(loc,signals['loc'])
    eq(order[:,:top],signals['ids'])
    np.testing.assert_allclose(values,signals['score'],atol=1e-15,rtol=0)
    ix,word=np.nonzero(visible&(a>=0))
    bucket=(m-1-a[ix,word])//64
    def accumulate(weights):
        return np.bincount(k*ix+bucket,weights=weights,minlength=k*n).reshape(n,k)
    mass=accumulate(score[ix,word])
    caps=accumulate(case[word]==2)
    def ages(pos):
        return np.where(pos<0,0,(m-1-pos)//64)
    for j,size in enumerate(sizes):
        q=1+(size-1).bit_length()
        begin=m-64*size
        candidates=loc[:,:q]>=begin
        any_hit=candidates.any(1)
        valid=visible&(a>=begin)
        best=(score*valid).argmax(1)
        full=np.where(valid.any(1),a[row,best],-1)
        unique=valid&(b<begin)
        one=np.where(unique.any(1),a[row,(score*unique).argmax(1)],-1)
        selected=np.where(any_hit,full,-1)
        won=np.where(any_hit,best,-1)
        probability=np.where(any_hit,score[row,best],0.)
        runner=np.sort(np.where(candidates,values[:,:q],0.),axis=1)[:,-2] if q>1 else np.zeros(n)
        runner=np.maximum(runner,values[:,q])
        certain=(probability>=.05)&(probability>=2*runner)
        present=any_hit&(selected>=blank)
        trial=alt[:,:q]>=begin
        alternate=np.where(trial.any(1),alt[row,trial.argmax(1)],-1)
        has=ages(selected)
        expected=dict(Recent=np.zeros(n),Index=has,Margin=has*certain,Boundary=has*present,
                      Guard=has*certain*present,Peak=ages(full),Unique=ages(one),Swap=ages(alternate),
                      Mass=mass[:,:size].argmax(1),Capital=caps[:,:size].argmax(1))
        assert set(actions)==set(expected)
        for k2,v in expected.items():
            eq(actions[k2][:,j],v,err_msg=f'{k2}/{size}')
        for k2,v in dict(hit=any_hit,swap_hit=trial.any(1),word=won,where=selected,age=has,
                         strong=certain,within=present,scan=full,
                         first=np.where(any_hit,candidates.argmax(1)+1,q)).items():
            eq(signals[k2][:,j],v)
        np.testing.assert_allclose(signals['best'][:,j],probability,rtol=0,atol=1e-15)
        np.testing.assert_allclose(signals['runner'][:,j],runner,rtol=0,atol=1e-15)
    return a,visible


def choices(out,tag,h,raw,per,masks,truth=None,story=None):
    acts=arrays(out/(tag+'choices.npz'))
    signals=arrays(out/(tag+'signals.npz'))
    sizes=(3,) if tag else SIZES
    assert h.shape==(len(raw),max(sizes)*64+96) and raw.shape[1]==10000
    n=len(h)
    order=np.random.default_rng(3332).permutation(n//per)
    eq(signals['pairs'],order.reshape(-1,2))
    partner=np.empty(n//per,dtype='i8')
    partner[order[::2]]=order[1::2]
    partner[order[1::2]]=order[::2]
    other=(partner[:,None]*per+np.arange(per)).ravel()
    found=[]
    for i in range(0,n,256):
        ix=slice(i,i+256)
        aa={k:v[ix] for k,v in acts.items()}
        ss={k:v[ix] for k,v in signals.items() if k!='pairs'}
        a,visible=check_batch(h[ix],raw[ix],raw[other[ix]],masks,sizes,aa,ss)
        if truth is not None:
            word=truth[ix]
            row=np.arange(len(word))
            loc=a[row,word]
            valid=(loc>=story[ix])&(loc>=0)&visible[row,word]
            found.append(np.where(valid,(2047-loc)//64,0))
    print('Index and independent full scan agree',tag or 'natural',n,flush=True)
    return acts,signals,np.concatenate(found) if found else None


def acceptance(log,j):
    aa=log['strong'][:,j]
    bb=log['within'][:,j]
    h=log['hit'][:,j]
    return dict(Recent=np.zeros_like(h),Index=h,Margin=aa,Boundary=bb,Guard=aa&bb,
                Swap=log['swap_hit'][:,j],Peak=log['scan'][:,j]!=-1)


def short_tests(out,p,masks):
    first=p[329]
    x=arrays(first/'panel.npz')
    cases=load(first/'rows.json')
    chosen=[i for i,r in enumerate(cases) if not r['pilot']]
    hist=x['history'][chosen]
    y=x['target'][chosen]
    truth=np.array([2-cases[i]['cue']//64 for i in chosen])
    forecasts=arrays(first/'forecast.npz')
    a,s,_=choices(out,'conditional-',hist,forecasts['interior'],1,masks)
    use=acceptance(s,0)
    cost=arrays(first/'costs.npz')['fixed']
    raw=use['Index']
    cond=dict(hits=raw.sum(),exposures=768,misses=(~raw).sum(),
              word_hits=(s['word'][:,0]==y).sum(),arms={})
    for k,val in a.items():
        u=val[:,0]
        hit=u==truth
        q=cost[np.arange(len(y)),2-u]
        rec=dict(bits=q.mean(),correct=hit.sum(),nonrecent=(u!=0).sum(),correct_on_miss=(hit&~raw).sum())
        if k in use:
            rec.update(accepted=use[k].sum(),correct_skipped=(hit&~use[k]).sum())
        cond['arms'][k]=rec
    older=p[325]
    old,_,_,pos=transfer_panel(older)
    a,s,_=choices(out,'paired-',old[-768:],forecasts['transfer'][-768:],2,masks)
    scores=np.stack([arrays(older/('results-'+k+'.npz'))['names'].reshape(-1,2)
                     for k in ('First','Middle','Recent')])
    use=acceptance(s,0)
    r=use['Index'].reshape(384,2)
    missing=~r.any(1)
    paired=dict(pairs=384,exposures=768,hits=r.sum(),misses=(~r).sum(),both=r.all(1).sum(),
                neither=missing.sum(),arms={})
    for k,val in a.items():
        ident=2-val[:,0]
        idx=ident.reshape(384,2)
        ok=(idx==pos[:,None]//64).all(1)
        changed=idx[:,0]!=idx[:,1]
        data=scores[ident,np.arange(768)]
        wins=(data[::2,0]>data[::2,1])&(data[1::2,0]<data[1::2,1])
        assert not (wins&~ok&~changed).any()
        rec=dict(wins=wins.sum(),located=ok.sum(),changed=changed.sum(),stable_wins=(wins&ok).sum(),
                 nonrecent=(ident!=2).sum(),wins_on_miss=(wins&missing).sum())
        if k in use:
            accept=use[k].reshape(384,2)
            both=accept.all(1)
            neither=(~accept).all(1)
            rec.update(accepted=accept.sum(),both=both.sum(),neither=neither.sum(),
                       wins_on_both=(wins&both).sum(),wins_on_neither=(wins&neither).sum())
        paired['arms'][k]=rec
    return cond,paired


def confidence(delta,flag,pairs):
    """Resample whole exchanges independently via replicate multiplicities."""
    values=delta.reshape(-1,8)[pairs].reshape(-1,16)
    active=flag.reshape(-1,8)[pairs].reshape(-1,16)
    top=np.where(active,values,0).sum(1)
    count=active.sum(1)
    samples=[]
    rng=np.random.default_rng(3333)
    for _ in range(5000):
        multiplicity=np.bincount(rng.integers(len(pairs),size=len(pairs)),minlength=len(pairs))
        samples.append((top@multiplicity)/(count@multiplicity))
    return dict(count=count.sum(),estimate=delta[flag].mean(),ci95=np.percentile(samples,[2.5,97.5]))


def natural(out,masks):
    panel=arrays(out/'panel.npz')
    seq=panel['ids'][2048:]
    h=np.stack([seq[:,i:i+2144] for i in range(0,449,64)],axis=1).reshape(-1,2144)
    target=seq[:,2144::64].reshape(-1)
    origin=(panel['origins'][2048:]-np.arange(8)*64).ravel()
    unrelated=origin>=2048
    query=arrays(out/'forecast.npz')['raw']
    act,log,location=choices(out,'',h,query,8,masks,target,origin)
    bank=arrays(out/'reader.npz')
    suffix=[]
    for i in range(0,len(h),256):
        q=unpack(query[i:i+256])
        suffix.extend(-np.log2(q[np.arange(len(q)),target[i:i+256]]))
    v={k:(y[:,:,1]-y[:,:,0])*np.log2(np.e) if y.ndim==3 else
       (y[:,1]-y[:,0])*np.log2(np.e) for k,y in bank.items()}
    v.update(suffix=np.array(suffix))
    equal_summary(arrays(out/'costs.npz'),v)
    assert v['fixed'].shape==(65536,32) and v['fixed'].min()>=0
    n=len(h)
    rows=np.arange(n)
    sweep={}
    def mean(x,ix):
        return x[ix].mean() if ix.sum() else None
    for j,size in enumerate(SIZES):
        valid=(location>0)&(location<size)
        assert not (valid&unrelated).any()
        use=acceptance(log,j)
        hit=use['Index']
        m=log['word'][:,j]==target
        arms={}
        for k,actions in act.items():
            age=actions[:,j]
            correct=(age==location)&valid
            bits=v['fixed'][rows,age]
            rec=dict(nonrecent=(age!=0).sum(),bits=bits.mean(),opportunity_bits=mean(bits,valid),
                     unrelated_bits=bits[unrelated].mean(),correct_address=correct.sum(),
                     on_miss_bits=mean(bits,~hit))
            if k in use:
                rec.update(accepted=use[k].sum(),fallback=(~use[k]).sum(),correct_skipped=(correct&~use[k]).sum())
            arms[k]=rec
        oracle=v['fixed'][rows,np.where(valid,location,0)]
        arms['Located']=dict(bits=oracle.mean(),opportunity_bits=mean(oracle,valid))
        sweep[str(size)]=dict(exposures=n,opportunities=valid.sum(),unrelated=unrelated.sum(),
                              budget=j+1,probes=n*(j+1),first_hit_or_limit=log['first'][:,j].sum(),
                              hits=hit.sum(),misses=(~hit).sum(),word_hits=m.sum(),
                              opportunity_word_hits=(m&valid).sum(),eligible_hits=use['Peak'].sum(),arms=arms)
    delta=v['fixed'][:,0]-v['fixed'][rows,act['Guard'][:,-1]]
    groups=dict(all=np.ones(n,bool),opportunity=location!=0,unrelated=unrelated)
    metrics={k:confidence(delta,x,log['pairs']) for k,x in groups.items()}
    ref={k:{s:v[k][ix].mean() for s,ix in groups.items()} for k in ('suffix','full288')}
    floor=dict(all=0.,opportunity=0.,unrelated=-.01)
    decision='success'
    for k,limit in floor.items():
        if metrics[k]['estimate']<=limit:
            decision='negative'
        elif metrics[k]['ci95'][0]<=limit and decision=='success':
            decision='inconclusive'
    return dict(vs_recent=metrics,sweep=sweep,references=ref,decision=decision)


def main(out,data,cache):
    result=load(out/'verified.json')
    assert result==load(out/'scores.json') and digest(out/'setup.json')==result['setup']
    cfg=load(out/'setup.json')
    assert cfg['spec_sha256']==digest(SPEC) and cfg['source']==digest(out/'source.json')
    for k,v in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==v
    for k,v in result['raw'].items():
        assert digest(out/(k+'.npz'))==v
    times=load(out/'timings.json')
    assert 0<times['memory']<8*1024**3
    assert len(times['reader']['fixed'])==32 and min(times['reader']['fixed'])>0
    assert min(times['clock'].values())>0 and min(times['index'].values())>0
    assert cfg['pilot']['opportunities']>=16 and cfg['pilot']['within_gain']>=.1
    assert cfg['pilot']['recent']<np.log2(10000)
    plan=load(SPEC)
    for gate,record in zip(plan['input']+plan['control']+plan['measurement'],cfg['observations'],strict=True):
        assert gate['group']==record['group'] and gate['metric']==record['metric']=='errors'
        assert gate['op']=='==' and record['count']>=gate['min_count'] and gate['limit']==record['value']==0
    assert qualify(out,data,cache)==cfg['qualification']
    p=paths(data)
    assert cfg['frozen']==load(p[329]/'setup.json')['frozen']
    masks=vocab_masks(p[257])
    conditional,paired=short_tests(out,p,masks)
    equal_summary(result['conditional'],conditional)
    equal_summary(result['paired'],paired)
    observed=natural(out,masks)
    equal_summary(result['natural'],observed)
    assert result['decision']==observed['decision']
    print('F333 data, inverted lookup, decisions, transfers and intervals agree',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    main(*map(Path,sys.argv[1:]))
