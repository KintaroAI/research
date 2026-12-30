"""F325. Choose fresh natural examples before any candidate address is scored."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import tokenizers
from tokenizers import Tokenizer

from audit257 import load, digest
from story_corpus import BASE, canonical
from subword_recheck import corpus_matches

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00313-subword-suffix.json'
PAIRS = (('Lily','Lucy'),('Tom','Sam'),('Ben','Max'),('Mia','Amy'),
         ('Tim','Bob'),('Anna','Emma'),('Sara','Rose'),('Jack','John'))
WORD = re.compile(r'\b(?:'+'|'.join(name for pair in PAIRS for name in pair)+r')\b')
SHARDS = range(36,46)
SETUPS = {
    228:'1ae8689573771c4fcdcc9a42c2797ec3cf57379baee645ccf2dbdae9f2766ad0',
    235:'3727a9dcb085cbc6818e6dc68aa095662561b1d33ee31c476b18485125a1834f',
    242:'bb7aef4655a9279bae32e92785ef0ce464cd635fa6d19395c11285c52cee50a9',
}
VERIFIED = {
    257:'3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b',
    258:'01a94285bab0d4ca75a999bf79d4ecc4a68f366086064fe7dd3fef2bf58b2fa4',
    263:'f1ca4a361f5b85e141e7624dada4a8668d67b93a3cfbdc4b2598c742bad6498b',
    289:'88541e149381dea8a18a8aaa5b144da4652b710f3be039d94d5b6fa31df74d68',
    293:'8d92c7bbc7545b5cfef5d475f30ea669381d44323e1a093022709774b16887b5',
    301:'6125fa9e187b16fb704e8b8fa6acd5ec659d8d49a45a97527c5d361af93188eb',
}
SOURCE = {228:'scatter',235:'deep',242:'transfer',257:'corpus',258:'dense',
          263:'recursive',289:'preserve',293:'prefix',301:'retrieve'}


def paths(data):
    return {i:data/f'exp_{i:05d}/001_{k}' for i,k in SOURCE.items()}


def code():
    return {x:digest(HERE/f'{x}.py') for x in
            ('suffix_panel','subword_recheck','story_corpus','audit257','recheck_archive')}


def inputs(data,cache):
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    sources=paths(data)
    prior={}
    for k,sha in SETUPS.items():
        path=sources[k]/'setup.json'
        assert digest(path)==sha
        prior[k]=load(path)
    f=sources[257]
    assert digest(f/'verified.json')==VERIFIED[257]
    stats=load(f/'verified.json')
    assert digest(f/'setup.json')==stats['setup'] and stats==load(f/'scores.json')
    old=load(f/'setup.json')
    for name,h in old['artifacts'].items():
        assert digest(f/name)==h
    assert digest(f/'train.bin')==stats['splits']['train']['sha']
    assert digest(cache/'manifest.json')==old['manifest']
    all_shards={**prior[235]['selection']['excluded'],**prior[235]['selection']['shards']}
    assert load(cache/'manifest.json')['shards'].items()<=all_shards.items()
    info=[r for x in prior.values() for k in ('rows','pilot') for r in x[k]]
    return all_shards,info,stats['splits']['train']


def read(job):
    k,h=job
    raw=(BASE/k).read_bytes()
    assert sha256(raw).hexdigest()==h,k
    return [x['story'].strip() for x in json.loads(raw)]


def canonicalized(job):
    return [canonical(t) for t in read(job)]


def records(text):
    """Same F158 first/second name and no alternative conditions. Distances by BPE below."""
    spans={}
    for m in WORD.finditer(text):
        spans.setdefault(m.group(),[]).append(m.start())
    for pair in PAIRS:
        for idx,name in enumerate(pair):
            loc=spans.get(name,[])
            if len(loc)<2:
                continue
            a,b=loc[:2]
            prefix=text[:b].casefold()
            if prefix.count(name.casefold())!=1 or pair[1-idx].casefold() in prefix:
                continue
            template=canonical(text[:a]+'\0'+text[a+len(name):b]).hex()
            yield dict(pair=pair,original=idx,first=a,target=b,template=template)


def encoding(tok,text,candidate):
    # Encode complete strings to test both variants at both positions.
    pair=candidate['pair']
    a,b=candidate['first'],candidate['target']
    size=len(pair[0])
    raw=[text[:a]+cue+text[a+size:b]+answer+text[b+size:] for cue in pair for answer in pair]
    full=tok.encode_batch(raw,add_special_tokens=False)
    all_ids=[x.ids for x in full]
    if len(set(map(len,all_ids)))!=1:
        return
    x=np.array(all_ids,dtype='<u2').reshape(2,2,-1)
    sources=np.flatnonzero(x[0,0]!=x[1,0])
    targets=np.flatnonzero(x[0,0]!=x[0,1])
    if len(sources)!=1 or len(targets)!=1:
        return
    c,y=int(sources[0]),int(targets[0])
    if not 96<=y-c-1<288:
        return
    # No changed neighboring punctuation or segmentation. Test the alternate pair as well.
    if not (np.array_equal(np.flatnonzero(x[0,1]!=x[1,1]),sources)
            and np.array_equal(np.flatnonzero(x[1,0]!=x[1,1]),targets)):
        return
    for i,seq in enumerate(full):
        for pos,word,off in [(c,pair[i//2],a),(y,pair[i%2],b)]:
            lo,hi=seq.offsets[pos]
            if hi!=off+size or not off-1<=lo<=off or raw[i][lo:hi].lstrip(' ')!=word:
                return
    return dict(**candidate,gap=y-c-1,printed=y),x[:,0,:y],x[0,:,y]


def shard(job):
    """First pass keeps candidates in input order. No reader or key is available here."""
    path,h,f257=job
    tok=Tokenizer.from_file(str(f257/'tokenizer.json'))
    names=[]
    ordinary=[]
    for i,text in enumerate(read((path,h))):
        if not text:
            continue
        # Defer full variant alignment until a single-pass distance test is plausible.
        candidates=list(records(text))
        viable=[]
        if candidates:
            original=tok.encode(text,add_special_tokens=False)
            for item in candidates:
                c=original.char_to_token(item['first'])
                y=original.char_to_token(item['target'])
                if c is None or y is None or not 96<=y-c-1<288:
                    continue
                value=encoding(tok,text,item)
                if value is not None:
                    viable.append(value)
        info=dict(shard=path,index=i,doc=canonical(text).hex())
        if viable:
            r,history,labels=max(viable,key=lambda v:v[0]['gap'])
            names.append(({**info,**r},history,labels))
        # Reserve ample distinct filler stories per shard, separate from the name pool.
        elif len(ordinary)<16000 and len(text)>=256:
            ordinary.append((info,text))
    return path,names,ordinary


def partition(n):
    for limit in (136,104,72):
        if n>=limit:
            return limit
    raise ValueError(f'Too few eligible balanced cases. Smallest band {n}')


def grouping(text):
    ids=text['gap']-96
    assert 0<=ids<192
    return ids//64


def complete_name(entry,filler,tok):
    item,prior,labels=entry
    y=item['printed']
    if y>=288:
        return dict(item,filler=None),prior[:,-288:],labels
    for other,text,ids in filler:
        if len(ids)<288-y:
            continue
        if any(name.casefold() in text.casefold() for name in item['pair']):
            continue
        fill=ids[-(288-y):]
        # The separator is encoded inside a document stream. A final detached
        # pair of newlines can be a different BPE. Validate both IDs.
        assert len(fill)==288-y
        other['used']=True
        return dict(item,filler={k:v for k,v in other.items() if k!='used'}),np.column_stack(
            (np.tile(fill,(2,1)),prior)),labels
    raise ValueError('No eligible distinct filler story')


def candidates(job,names,ordinary,tok,seen,templates):
    path=job
    # Within a shard draw fillers and natural stories from a disjoint pool.
    rng=np.random.default_rng([3251,int(path[4:6])])
    sources=[]
    for info,text in ordinary:
        key=bytes.fromhex(info['doc'])
        if key not in seen:
            seen.add(key)
            sources.append((info,text))
    x=tok.encode_batch([text+'\n\nOnce' for _,text in sources],add_special_tokens=False)
    doc=[]
    def sentry(a):
        ids=a.ids
        assert tok.decode(ids[-3:],skip_special_tokens=False)=='\n\nOnce'
        return np.array(ids[:-1],dtype='<u2')
    for (info,text),seq in zip(sources,x,strict=True):
        if len(seq.ids)<131:
            continue
        ids=sentry(seq)
        doc.append((info,text,ids))
    # Never reuse a filler, even if its example is later excluded.
    names_ready=[]
    for info,history,labels in names:
        key=bytes.fromhex(info['doc'])
        if key in seen or info['template'] in templates:
            continue
        seen.add(key)
        templates.add(info['template'])
        filler=(v for v in doc if not v[0].get('used'))
        names_ready.append(complete_name((info,history,labels),filler,tok))
    available=[v for v in doc if not v[0].get('used')]
    a,b=[],[]
    for info,text,ids in available:
        size=len(ids)-2
        if len(a)<128 and size>=320:
            start=int(rng.integers(0,size-320+1))
            a.append((dict(info,start=start),ids[start:start+320]))
            info['used']=True
        elif len(b)<128 and size>=128:
            b.append((dict(info,start=0),ids[:128]))
            info['used']=True
        if len(a)==len(b)==128:
            break
    assert len(a)==len(b)==128
    fillers=(v for v in available if not v[0].get('used') and len(v[2])>=192)
    for i,(info,ids) in enumerate(b):
        fill,_,prev=next(fillers)
        b[i]=(dict(info,filler=fill),np.concatenate([prev[-192:],ids]))
    return names_ready,a,b


def select(jobs,path,corpus_meta,prior):
    seen={bytes.fromhex(r['doc']) for r in prior}
    templates={r['template'] for r in prior}
    pooljobs=[(f'data{k:02d}.json',jobs[f'data{k:02d}.json']) for k in (*range(36),49)]
    tokenpath=path/'tokenizer.json'
    with ProcessPoolExecutor(max_workers=6) as pool:
        for known in pool.map(canonicalized,pooljobs):
            seen.update(known)
        reserved=len(seen)
        print('Excluded',reserved,'documents')
        # Worker processes tokenize candidate names. The main process assigns
        # documents in shard and row order for deterministic exclusion.
        search=[(f'data{k}.json',jobs[f'data{k}.json'],path) for k in SHARDS]
        results=pool.map(shard,search)
        tok=Tokenizer.from_file(str(tokenpath))
        names,normal,unrelated=[],[],[]
        for part,store,other in results:
            ready,a,b=candidates(part,store,other,tok,seen,templates)
            names.extend(ready)
            normal.extend(a)
            unrelated.extend(b)
            print(part,Counter(grouping(r) for r,_,_ in ready),len(a),len(b))
    # Reject matches for every alternative before taking the balanced sample.
    requests=dict(
        query=np.stack([h[0,-96:] for _,h,_ in names]),
        block=np.concatenate([h[:,64*(2-grouping(r)):64*(3-grouping(r))] for r,h,_ in names]),
        natural=np.stack([h[-128:] for _,h in normal]),
        unrelated=np.stack([h[-128:] for _,h in unrelated]))
    train=np.memmap(path/'train.bin',mode='r',dtype='<u2')
    freq=np.array(corpus_meta['frequencies'])
    hits=corpus_matches(train,requests,freq)
    excluded=hits['query']|hits['block'].reshape(-1,2).any(1)
    print('Training matches', {k:int(v.sum()) for k,v in hits.items()})
    buckets=[[] for _ in range(3)]
    counts={}
    for k in SHARDS:
        groups=[[] for _ in range(3)]
        for i,(r,h,y) in enumerate(names):
            if not excluded[i] and r['shard']==f'data{k}.json':
                groups[grouping(r)].append((r,h,y))
        n=min(32,*map(len,groups))
        counts[k]=dict(eligible=list(map(len,groups)),balanced=n)
        for band,found in zip(buckets,groups,strict=True):
            band.extend(found[:n])
    print('Balanced counts',counts)
    width=partition(min(map(len,buckets)))
    taken=[x for group in buckets for x in group[:width]]
    text=[]
    for key,items in [('natural',normal),('unrelated',unrelated)]:
        eligible=[v for v,flag in zip(items,hits[key],strict=True) if not flag]
        assert len(eligible)>=1056
        text.extend(eligible[:1056])
    records=dict(names=[r for r,_,_ in taken],text=[r for r,h in text])
    packet=dict(context=np.stack([h for _,h,_ in taken]),answers=np.stack([y for _,_,y in taken]),
                text=np.stack([h for _,h in text]))
    counts=dict(reserved=reserved,counts=counts,width=width,
                candidates=len(names),natural=len(normal),unrelated=len(unrelated),
                rejected_names=int(excluded.sum()),hits={k:int(v.sum()) for k,v in hits.items()})
    return records,packet,counts


def build(out,data,cache):
    out.mkdir(exist_ok=True,parents=True)
    shards,prior,meta=inputs(data,cache)
    job={k:v for k,v in shards.items() if int(k[4:6])<=45 or k=='data49.json'}
    f257=paths(data)[257]
    records,packet,counts=select(job,f257,meta,prior)
    def write(name,x):
        with (out/name).open('x') as f:
            json.dump(x,f,sort_keys=True,allow_nan=False)
            f.write('\n')
    write('rows.json',records)
    with (out/'panel.npz').open('xb') as f:
        np.savez(f,**packet)
    setup=dict(spec=digest(SPEC),shards=job,counts=counts,code=code(),
               library=tokenizers.__version__,numpy=np.__version__,
               rows=digest(out/'rows.json'),panel=digest(out/'panel.npz'))
    write('source.json',setup)
    print('F325 prepared',counts)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    build(*map(Path,sys.argv[1:]))
