"""F325. Independent CPU checks on original documents, address choices and outcomes."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer

from audit257 import digest, load
from audit311 import overlap
from story_corpus import BASE
from suffix_panel import SPEC, HERE, VERIFIED, SETUPS, PAIRS, paths

eq=np.testing.assert_array_equal


def canonical(text):
    return sha256(' '.join(text.casefold().split()).encode()).hexdigest()


def overlap_doc(job):
    name,expected,used=job
    raw=(BASE/name).read_bytes()
    assert sha256(raw).hexdigest()==expected
    return sum(canonical(row['story']) in used for row in json.loads(raw))


def prior_rows(data):
    records=[]
    for key,expected in SETUPS.items():
        path=paths(data)[key]/'setup.json'
        assert digest(path)==expected
        cfg=load(path)
        records.extend(cfg['rows']+cfg['pilot'])
    return records


def documents(meta,rows,data):
    """Open each selected source by index. Verify exclusion on all reserved documents."""
    chosen=defaultdict(list)
    for row in rows['names']+rows['text']:
        chosen[row['shard']].append(row)
        if row.get('filler') is not None:
            chosen[row['filler']['shard']].append(row['filler'])
    old=prior_rows(data)
    lookup={}
    for name,batch in chosen.items():
        assert 36<=int(name[4:6])<=45
        raw=(BASE/name).read_bytes()
        assert sha256(raw).hexdigest()==meta['shards'][name]
        docs=json.loads(raw)
        for row in batch:
            text=docs[row['index']]['story'].strip()
            assert canonical(text)==row['doc'] and row['doc'] not in lookup
            lookup[row['doc']]=text
        del docs
    banned={r['doc'] for r in old}
    assert banned.isdisjoint(lookup)
    templates={r['template'] for r in rows['names']}
    assert len(templates)==len(rows['names']) and templates.isdisjoint({r['template'] for r in old})
    listed=load(paths(data)[235]/'setup.json')['selection']
    hashes={**listed['excluded'],**listed['shards']}
    assert all(hashes[k]==v for k,v in meta['shards'].items())
    jobs=[(k,hashes[k],set(lookup)) for k in [f'data{i:02d}.json' for i in (*range(36),49)]]
    with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context('spawn')) as pool:
        assert sum(pool.map(overlap_doc,jobs))==0
    print('Exclusive documents',len(lookup))
    return lookup


def inspect_names(texts,tok,rows,x):
    m=len(rows)
    assert m in (408,312,216)
    counters=[Counter() for _ in range(3)]
    blocks=[]
    for i,row in enumerate(rows):
        text=texts[row['doc']]
        pair=row['pair']
        assert tuple(pair) in PAIRS
        name=pair[row['original']]
        alt=pair[1-row['original']]
        positions=[z.start() for z in re.finditer(r'\b'+name+r'\b',text)]
        a,b=positions[:2]
        z=len(name)
        assert [a,b]==[row['first'],row['target']]
        assert canonical(text[:a]+'\0'+text[a+z:b])==row['template']
        assert text[:b].casefold().count(name.casefold())==1 and alt.casefold() not in text[:b].casefold()
        fill=row['filler']
        prefix='' if fill is None else texts[fill['doc']]+'\n\n'
        assert all(item.casefold() not in prefix.casefold() for item in pair)
        gap=row['gap']
        assert 96<=gap<288 and (gap-96)//64==i//(m//3)
        candidate=287-gap
        assert row['printed']>=gap+1
        observed=x['context'][i]
        assert np.flatnonzero(observed[0]!=observed[1]).tolist()==[candidate]
        assert x['answers'][i,0]!=x['answers'][i,1]
        for j,left in enumerate(pair):
            for k,right in enumerate(pair):
                edited=text[:a]+left+text[a+z:b]+right+text[b+z:]
                whole=tok.encode(prefix+edited,add_special_tokens=False)
                p=whole.char_to_token(len(prefix)+b)
                c=whole.char_to_token(len(prefix)+a)
                assert p>=288 and p-c-1==gap
                assert tok.decode([whole.ids[p]]).lstrip(' ')==right
                assert tok.decode([whole.ids[c]]).lstrip(' ')==left
                assert tok.encode(edited,add_special_tokens=False).char_to_token(b)==row['printed']
                eq(observed[j],whole.ids[p-288:p])
                assert x['answers'][i,k]==whole.ids[p]
            blocks.append(observed[j,64*(candidate//64):64*(1+candidate//64)])
        counters[i//(m//3)][row['shard']]+=1
    assert counters[0]==counters[1]==counters[2] and max(counters[0].values())<=32
    return np.stack(blocks)


def inspect_text(texts,tok,rows,x):
    assert len(rows)==2112
    for i,row in enumerate(rows):
        story=texts[row['doc']]
        start=row['start']
        if i<1056:
            assert 'filler' not in row
            ids=tok.encode(story,add_special_tokens=False).ids[start:start+320]
        else:
            assert start==0
            attached=texts[row['filler']['doc']]+'\n\n'
            encoded=tok.encode(attached+story,add_special_tokens=False)
            a=encoded.char_to_token(len(attached))
            ids=encoded.ids[a-192:a+128]
            eq(ids[192:],tok.encode(story,add_special_tokens=False).ids[:128])
        eq(x[i],ids)


def qualify(out,data,cache):
    meta=load(out/'source.json')
    assert digest(out/'rows.json')==meta['rows'] and digest(out/'panel.npz')==meta['panel']
    assert digest(SPEC)==meta['spec'] and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for script,h in meta['code'].items():
        assert digest(HERE/(script+'.py'))==h
    f=paths(data)[257]
    check=load(f/'verified.json')
    assert digest(f/'verified.json')==VERIFIED[257]
    assert check['setup']==digest(f/'setup.json')
    setup=load(f/'setup.json')
    assert setup['manifest']==digest(cache/'manifest.json')
    assert setup['artifacts']['tokenizer.json']==digest(f/'tokenizer.json')
    assert check['splits']['train']['sha']==digest(f/'train.bin')
    rows=load(out/'rows.json')
    with np.load(out/'panel.npz',allow_pickle=False) as z:
        x=dict(z)
    assert set(x)=={'text','context','answers'}
    assert x['context'].shape==(len(rows['names']),2,288)
    assert x['text'].shape==(2112,320) and x['answers'].shape==(len(rows['names']),2)
    assert all(a.dtype==np.dtype('<u2') and a.max()<10000 for a in x.values())
    texts=documents(meta,rows,data)
    tok=Tokenizer.from_file(str(f/'tokenizer.json'))
    blocks=inspect_names(texts,tok,rows['names'],x)
    inspect_text(texts,tok,rows['text'],x['text'])
    print('Four intact spellings and all targets reproduced',len(rows['names']),len(rows['text']))
    train=np.memmap(f/'train.bin',mode='r',dtype='<u2')
    for matrix in (blocks,x['context'][:,0,-96:],x['text'][:,-128:]):
        assert len({bytes(row) for row in matrix})==len(matrix)
        hits=overlap(train,matrix)
        assert not hits.any()
        print('Zero exact training hits',matrix.shape)
    return dict(distinct_documents=len(texts),name_pairs=len(rows['names']),
                targets=len(rows['text']),training_ids=len(train))


def audit_hashes(out,data,cache):
    header=load(out/'setup.json')
    result=load(out/'verified.json')
    assert result==load(out/'scores.json')
    assert result['setup']==digest(out/'setup.json')
    assert header['spec_sha256']==digest(SPEC)
    assert header['source']==digest(out/'source.json')
    for stem,sha in header['code'].items():
        assert digest(HERE/(stem+'.py'))==sha
    for n,sha in VERIFIED.items():
        root=paths(data)[n]
        assert header[f'f{n}']==sha==digest(root/'verified.json')
        ref=load(root/'verified.json')
        assert ref==load(root/'scores.json')
        assert digest(root/'setup.json')==(ref['training']['setup'] if n==258 else ref['setup'])
        if n in (258,263,289):
            item,known={258:('terminal','training'),263:('Mean','updates'),289:('Both','training')}[n]
            record=ref[known] if n==258 else ref[known][item]
            assert digest(root/(item+'.pt'))==record['weights']
        if n==301:
            assert digest(root/'key-Both.npz')==ref['raw']['key-Both']
        if n==293:
            for stem in ('results-Full','examples'):
                assert digest(root/(stem+'.npz'))==ref['raw'][stem]
    for stem,sha in result['raw'].items():
        assert digest(out/(stem+'.npz'))==sha
    timing=load(out/'timings.json')
    assert all(np.isfinite(t) and t>0 for t in timing.values())
    spec=load(SPEC)
    gates=spec['input']+spec['control']+spec['measurement']
    for need,row in zip(gates,header['observations'],strict=True):
        assert need['group']==row['group'] and need['metric']==row['metric']=='errors'
        assert need['op']=='==' and need['limit']==row['value']==0 and row['count']>=need['min_count']
    pilot=header['pilot']
    assert len(pilot['wins'])==3 and min(pilot['wins'])>=2
    assert len(pilot['bits'])==2 and max(pilot['bits'])<np.log2(10000)
    assert qualify(out,data,cache)==pilot['input']
    return result


def unpack(out,name):
    with np.load(out/(name+'.npz'),allow_pickle=False) as z:
        return dict(z)


def report_rows(out):
    src=unpack(out,'panel')
    cues=[]
    histories=[]
    for j,clause in enumerate(np.split(src['context'],3)):
        for a,b in clause[8:]:
            c,=np.flatnonzero(a!=b)
            assert c//64==2-j
            cues.append(c//64)
            histories.extend([a,b])
    ordinary=np.vstack([part[32:] for part in np.split(src['text'],2)])
    return np.vstack([ordinary[:,:288],histories]),ordinary[:,288:],np.array(cues)


def addresses(out,data,history,m):
    """Reconstruct all addresses. Only the likelihood calculation depends on saved GPU costs."""
    keys=unpack(out,'keys')
    signals=unpack(out,'signals')
    actual=unpack(out,'addresses')
    n=len(history)
    def feature(name):
        with np.load(paths(data)[301]/'key-Both.npz') as ref:
            mean=ref[name+'val'].view('<f2').mean(0,dtype='f8')
        slots=keys[name].view('<f2').astype('f8')
        assert np.max(abs((slots.reshape(-1,256)**2).sum(-1)-1))<.002
        if name=='q':
            slots=slots.reshape(n,6,-1).mean(1)
        shifted=slots-mean
        return shifted/np.sqrt((shifted**2).sum(1))[:,None]
    p=feature('p')
    q=feature('q')
    reference=(p.reshape(n,3,512)@q[:,:,None]).squeeze(-1)
    np.testing.assert_allclose(signals['cosine'],reference,rtol=0,atol=1e-12)
    planes=np.random.default_rng(3252).standard_normal((512,384),dtype='f4').astype('f8')
    ps=(planes.T@p.T).T>=0
    qs=(planes.T@q.T).T>=0
    eq(ps,np.unpackbits(keys['ps'],axis=-1))
    eq(qs,np.unpackbits(keys['qs'],axis=-1))
    matches=(ps.reshape(n,3,-1)==qs[:,None]).sum(-1)
    eq(signals['bits'],matches)
    assert signals['price'].shape==(n,3,96)
    assert signals['price'].min()>=0 and np.isfinite(signals['price']).all()
    lex=[bytes.fromhex(h) for h in load(paths(data)[257]/'pieces.json')]
    def grams(chunks):
        s=b''.join(chunks).decode('utf8',errors='replace').casefold()
        return set(zip(s,s[1:],s[2:]))
    def best(v,tie):
        return min(range(3),key=lambda j:(-v[j],tie[j]))
    rng=np.random.default_rng(3253)
    rows=rng.permuted(np.tile(np.arange(3),(n-m,1)),axis=1)
    tie=np.vstack([rows[:2048],rows[2048:].repeat(2,axis=0)])
    eq(signals['priority'],tie)
    eq(keys['qs'][2048::2],keys['qs'][2049::2])
    wanted=set(['First','Middle','Recent','Guard','Sign','Float','Trigram','Intro','Likelihood'])
    assert set(actual)==wanted
    for i,x in enumerate(history):
        line=[lex[k] for k in x]
        qgram=grams(line[192:])
        similarities=[]
        for j in range(3):
            ga=grams(line[j*64:j*64+64])
            similarities.append(len(ga&qgram)/(len(ga)+len(qgram)-len(ga&qgram)))
        eq(signals['surface'][i],similarities)
        intro=2
        for marker in re.finditer(rb'(?i)\b(?:called|named)\s+([a-z]+)\b',b''.join(line)):
            offset=marker.start(1)
            for j,chunk in enumerate(line):
                offset-=len(chunk)
                if offset<0:
                    intro=min(j//64,2)
                    break
        assert signals['intro'][i]==intro
        prices=np.sum(signals['price'][i],axis=1)
        a=best(-prices,tie[i])
        b=best(matches[i],tie[i])
        test=dict(First=0,Middle=1,Recent=2,Sign=b,
                  Guard=b if matches[i,b]>=matches[i,2]+20 else 2,
                  Float=best(signals['cosine'][i],tie[i]),
                  Trigram=best(similarities,tie[i]),Intro=intro,
                  Likelihood=a if prices[2]-prices[a]>=3 else 2)
        assert all(actual[name][i]==addr for name,addr in test.items())
    return actual


def verify_inputs(out,history,targets,cue,choices):
    sets={}
    for name in [*choices,'Located','Full','Suffix']:
        data=unpack(out,'results-'+name)
        assert all(np.isfinite(x).all() for x in data.values())
        if name in ('Full','Suffix'):
            width=288 if name=='Full' else 96
            eq(history[:,-width:],data['ids'])
        else:
            if name=='Located':
                addr=cue.repeat(2)
                past=history[2048:]
            else:
                addr=choices[name]
                past=history
            eq(data['ids'][:,64:],past[:,192:])
            src=past[np.arange(len(addr))[:,None],64*addr[:,None]+np.arange(64)]
            eq(data['ids'][:,:64],src)
        assert data['names'].shape==(len(cue),2,2)
        if name!='Located':
            assert data['cost'].shape==targets.shape==data['pred'].shape
            assert (data['cost']>=0).all() and data['pred'].max()<10000
        sets[name]=data
    # Direct reader equality whenever a fixed-address run receives the same text.
    for j,static in enumerate(('First','Middle','Recent')):
        ref=sets[static]
        for key,decision in choices.items():
            target=sets[key]
            for field in ('cost','pred'):
                ok=decision[:2048]==j
                eq(ref[field][ok],target[field][ok])
            hit=decision[2048:]==j
            eq(ref['names'].reshape(-1,2)[hit],target['names'].reshape(-1,2)[hit])
        eq(ref['names'][cue==j],sets['Located']['names'][cue==j])
    eq(sets['Suffix']['names'][:,0],sets['Suffix']['names'][:,1])
    return sets


def equal_summary(result,ref):
    if isinstance(ref,dict):
        assert set(result)==set(ref),(set(result)^set(ref))
        for k in ref:
            equal_summary(result[k],ref[k])
    elif isinstance(ref,str):
        assert result==ref
    else:
        np.testing.assert_allclose(result,ref,rtol=0,atol=1e-11)


def recount(outcomes,choices,cue,targets,summary):
    values={}
    options=(*outcomes,'Random')
    assert set(options)==set(summary['arms'])
    for name in options:
        views=['Recent','Middle','First'] if name=='Random' else [name]
        scores=np.stack([outcomes[k]['names'] for k in views])
        difference=scores[:,:,:,0]-scores[:,:,:,1]
        correct=(difference[:,:,0]>0)&(difference[:,:,1]<0)
        wins=correct.mean(0)
        vals=values[name]=dict(wins=wins)
        visible=dict(wins=wins.sum(),by_gap=[x.mean() for x in np.split(wins,3)])
        if views[0] in choices:
            coords=np.stack([choices[k][2048:].reshape(-1,2) for k in views])
            stable=coords[:,:,0]==coords[:,:,1]
            good=(coords[:,:,0]==cue)&stable
            eq(correct&stable,correct&good)
            vals['stable']=(correct&good).mean(0)
            visible.update(located=good.mean(0).sum(),changed=(~stable).mean(0).sum(),
                           stable_wins=vals['stable'].sum(),
                           by_gap_location=[x.mean() for x in np.split(good.mean(0),3)],
                           older_fraction=1-(coords==2).mean())
        if name!='Located':
            for group,i in [('natural',0),('unrelated',1024)]:
                ix=slice(i,i+1024)
                cost=np.stack([outcomes[k]['cost'][ix] for k in views])
                accuracy=np.stack([outcomes[k]['pred'][ix]==targets[ix] for k in views])
                vals[group]=-cost.mean(0).mean(1)
                row=dict(bits=-vals[group].mean(),first=cost[:,:,0].mean(),accuracy=accuracy.mean())
                if views[0] in choices:
                    row['older_fraction']=1-np.mean([np.mean(choices[k][ix]==2) for k in views])
                visible[group]=row
        equal_summary(summary['arms'][name],visible)
    ref=values['Recent']
    for name in options:
        if name=='Recent':
            continue
        table={}
        for k,x in values[name].items():
            delta=x-ref[k]
            parts=3 if k in ('wins','stable') else 1
            n=len(delta)//parts
            rng=np.random.default_rng(3254)
            draw=rng.integers(n,size=(5000,parts,n))
            # Sum estimates one group at a time, using the same paired indices.
            sums=sum(part[ix].sum(1) for part,ix in zip(np.split(delta,parts),draw.transpose(1,0,2),strict=True))
            table[k]=dict(estimate=delta.mean(),ci95=np.percentile(sums/len(delta),[2.5,97.5]))
        if 'natural' in table:
            limits={'wins':0,'natural':-.01,'unrelated':-.01}
            result='success'
            for k,floor in limits.items():
                if table[k]['estimate']<=floor:
                    result='negative'
                elif table[k]['ci95'][0]<=floor and result=='success':
                    result='inconclusive'
            table['decision']=result
        equal_summary(summary['vs_recent'][name],table)
    assert summary['decision']==summary['vs_recent']['Guard']['decision']


def main(out,data,cache):
    result=audit_hashes(out,data,cache)
    history,targets,cue=report_rows(out)
    chosen=addresses(out,data,history,len(cue))
    outcomes=verify_inputs(out,history,targets,cue,chosen)
    recount(outcomes,chosen,cue,targets,result)
    print('F325 archive, positions, readouts and confidence intervals match.',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    main(*map(Path,sys.argv[1:]))
