"""F358. Lock disjoint source panels and verify training exclusion before loading a model."""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
import re
import sys
import numpy as np
from tokenizers import Tokenizer

from audit257 import digest,load
from story_corpus import BASE,canonical
import subword_categories as earlier
from subword_holdout import write


HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00346-subword-actions.json'
MODULES=('action_panel','subword_categories','subword_holdout','story_corpus','subword_dose',
         'subword_recursion','prevention_panel','sibling_tree','audit257')
NAMES=('Verbs','Adjectives')
VERBS="""walked ran jumped climbed hopped crawled flew swam
asked told answered whispered shouted replied yelled exclaimed
thought knew remembered forgot decided understood realized wondered
saw heard watched looked listened smelled tasted touched
helped hugged kissed thanked shared gave waved saved
pushed pulled picked lifted dropped held grabbed carried
made drew painted built wrote created decorated folded
sat stood lay stayed slept rested stopped waited"""
ADJECTIVES="""big small huge tiny large little giant tall
red blue green yellow pink purple white black
happy sad angry upset excited scared worried proud
kind nice friendly gentle helpful honest polite rude
soft hard rough smooth wet dry hot cold
yummy delicious tasty sour juicy sweet spicy bitter
pretty beautiful lovely cute wonderful amazing great perfect
hungry thirsty tired sleepy weak sick healthy asleep"""
CATEGORIES=[["Movement","Speech","Thinking","Perception","Social support and contact","Object handling","Making and decorating","Posture and rest"],["Size","Color","Emotion","Social traits","Physical sensation","Flavor and food","Appearance and praise","Bodily state"]]
CUES=(set('he she it i they you we then and also just'.split()),
      set('a an the his her its their your our my this that these those some was is were are am be '
          'very so too really felt got seemed looked'.split()))
NEUTRAL=('did','good')
SOURCES=(43,44,45)
POS=np.repeat([4,11],12)
DONORS=np.r_[:384,768:1152]
CAP=512
ARCHIVES={
    257:('corpus','3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b'),
    313:('filtered','620fc9ef11d10677dce731a84580920924bd793738cfe0b9efaae11a2a33d508'),
    314:('dose','db0775326205317ccf5e7adc855777a3341dd918228b6d8a07f746eee47a0908'),
    327:('sibling','6e54ef85075a56684ba9e8bfd3ae31f9f20ef4bd0192d075b7c28ae700a98bba'),
    328:('fresh','f10ae44694412cf0efba0ba56e3ca483a6e5a0ed8a15a102bfc7992ca8975564'),
    330:('referent','b9bca6afbbe9e9e9481b7fd9bfd2cb41280412fe05b565e21a51e55843a2bad2')}
PANELS={313:'51c42a62be998d55c6107e0f1daf6bf92a0ba34bfb5a218028887fe917f6cc1d',
        328:'a3a71ccafa9ec77f9c1fafd0e96d6e7f94bf90ae445843ee4d8194a952ff3b87',
        330:'edc423fa179ba093aecbe74172f855d308259078a03670badadcfcfb838bf0cd'}


def stamp(x):
    return sha256(np.ascontiguousarray(x)).hexdigest()


def banks():
    rng=np.random.default_rng(3581)
    words=[]
    for panel,groups in zip((VERBS,ADJECTIVES),CATEGORIES):
        blocks=[]
        for line,label in zip(panel.splitlines(),groups,strict=True):
            assert f'| {label} | {", ".join(line.split())} |' in SPEC.with_suffix('.md').read_text()
            blocks.append(rng.permutation(line.split()))
        words.append(np.asarray(blocks).reshape(8,2,4).transpose(1,0,2).reshape(-1))
    return np.stack(words)


def sources(root):
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    prior=root/'exp_00235/001_deep/setup.json'
    assert digest(prior)=='3727a9dcb085cbc6818e6dc68aa095662561b1d33ee31c476b18485125a1834f'
    selection=load(prior)['selection']
    hashes={**selection['excluded'],**selection['shards']}
    assert len(hashes)==50
    paths={}
    for n,(suffix,h) in ARCHIVES.items():
        p=paths[n]=root/f'exp_{n:05d}'/('001_'+suffix)
        assert digest(p/'verified.json')==h
        assert digest(p/'setup.json')==load(p/'verified.json')['setup']
        if n in PANELS:
            assert digest(p/'panel.npz')==PANELS[n]
    f=paths[257]
    for k,v in load(f/'setup.json')['artifacts'].items():
        assert digest(f/k)==v
    assert digest(f/'train.bin')==load(f/'verified.json')['splits']['train']['sha']
    tok=Tokenizer.from_file(str(f/'tokenizer.json'))
    pieces=[bytes.fromhex(x) for x in load(f/'pieces.json')]
    terms=banks()
    def token(w):
        x=' '+w
        k=pieces.index(x.encode())
        assert tok.encode(x).ids==[k] and tok.decode([k])==x
        return k
    markers=np.array([[token(w) for w in names] for names in terms],dtype='<u2')
    neutral=np.array([token(t) for t in NEUTRAL],dtype='<u2')
    assert len(set(markers.flatten())|set(neutral))==130 and markers.shape==(2,64)
    older=set()
    for i in PANELS:
        with np.load(paths[i]/'panel.npz') as z:
            assert not np.isin(markers,z['markers']).any()
            x=z['ids'].reshape(-1,16).astype('<u2')
            p=z['pos'].reshape(-1)
            for replace in (None,int(z['neutral']),10000):
                if replace is not None:
                    x[np.arange(len(x)),p]=replace
                older.update(map(bytes,x))
    return paths,hashes,tok,pieces,terms,markers,neutral,older


def masked(seq,pos):
    x=np.asarray(seq,dtype='<u2').copy()
    x[pos]=10000
    return bytes(x)


def valid(kind,word,text,pos,pieces,ids):
    middle=sum(len(pieces[v]) for v in ids[:pos])
    left=text[:middle]
    end=middle+1+len(word)
    before=re.search(r'\b([A-Za-z]+)\Z',left)
    if not before or before[1].lower() not in CUES[kind]:
        return False
    if text[middle:end]!=' '+word or not earlier.boundary(text,end):
        return False
    if word=='kind' and re.match(r'\s+of\b',text[end:].lower()):
        return False
    panel=(VERBS,ADJECTIVES)[kind]
    excluded=set(panel.split()+[NEUTRAL[kind]])
    matches=[w for w in earlier.LETTERS.findall(text.lower()) if w in excluded]
    return matches==[word]


def collect(hashes,tok,pieces,terms,markers,older):
    names=[f'data{j}.json' for j in SOURCES]
    other={k:v for k,v in hashes.items() if k not in names}
    assert len(other)==47
    banned=earlier.holdout.exclude(dict(prior=[],excluded=other))
    ask={int(j):(kind,str(w)) for kind,row in enumerate(markers)
         for j,w in zip(row,terms[kind])}
    pools={(k,w,p):[] for k,v in enumerate(terms) for w in v for p in (4,11)}
    frames=set(older)
    summary={}
    for shard,name in zip(SOURCES,names):
        assert digest(BASE/name)==hashes[name]
        corpus=load(BASE/name)
        count=Counter()
        for start in range(0,len(corpus),512):
            batch=[]
            for n,r in enumerate(corpus[start:start+512],start):
                text=r['story'].strip()
                doc=canonical(text)
                count['seen']+=1
                if doc in banned:
                    count['excluded']+=1
                    continue
                banned.add(doc)
                batch.append((text,doc.hex(),n))
            encoded=tok.encode_batch_fast([text for text,_,_ in batch],add_special_tokens=False)
            for (_,doc,index),enc in zip(batch,encoded,strict=True):
                ids=enc.ids
                used=set()
                for j,m in enumerate(ids):
                    if m not in ask:
                        continue
                    k,w=ask[m]
                    for p in (4,11):
                        key=k,w,p
                        if key in used or len(pools[key])>=CAP:
                            continue
                        first=j-p
                        if first<0 or first+16>len(ids):
                            continue
                        seq=ids[first:first+16]
                        raw=b''.join(pieces[u] for u in seq)
                        if not raw.isascii():
                            continue
                        view=raw.decode()
                        edge=(pieces[ids[first-1]][-1:] if first else b' ')+raw
                        edge+=(pieces[ids[first+16]][:1] if first+16<len(ids) else b' ')
                        if not edge.isascii() or not earlier.boundary(edge.decode(),1) or not earlier.boundary(edge.decode(),1+len(raw)):
                            continue
                        if not valid(k,w,view,p,pieces,seq):
                            continue
                        frame=masked(seq,p)
                        if frame in frames or bytes(np.array(seq,'<u2')) in older:
                            continue
                        if tok.encode(view).ids!=seq:
                            continue
                        frames.add(frame)
                        used.add(key)
                        row=earlier.Row(w,p,tuple(seq),view,doc,shard,index,first,0)
                        pools[key].append(row)
                        count['eligible']+=1
            if min(map(len,pools.values()))>=CAP:
                break
        del corpus
        summary[name]=dict(count)
        print(name,summary[name],min((len(v),k) for k,v in pools.items()),flush=True)
        if min(map(len,pools.values()))>=CAP:
            break
    assert min(map(len,pools.values()))>=12
    return pools,summary


def training(paths):
    """Reconstruct both altered-ID curricula as well as the raw stream."""
    import subword_dose as dose
    import sibling_tree as sibling
    train=np.memmap(paths[257]/'train.bin',mode='r',dtype='<u2')
    yield 'F257',train
    a=paths[314]
    archive=load(a/'verified.json')
    assert digest(a/'Eight-updates.npz')==archive['updates']['Eight']['log']
    # The updates log indexes draws, not corpus offsets. Recreate the source offsets.
    config=load(a/'setup.json')
    starts=dose.rec.schedule(len(train))[0]
    assert stamp(starts)==config['starts']
    ix=np.load(a/'Eight-updates.npz')['starts']
    np.testing.assert_array_equal(ix,np.arange(starts.size).reshape(starts.shape))
    positions=dose.extra(dose.test.injections())
    assert stamp(positions['pos'])==config['positions'] and stamp(positions['ids'])==config['values']
    altered,_=dose.prepared(train,starts,positions,8)
    assert stamp(altered)==config['prepared']['Eight']
    assert digest(a/'Eight-exposure.npz')==archive['files']['Eight']
    altered[np.arange(len(altered)),positions['pos'][:,0]]=positions['ids'][:,0]
    hist=np.bincount(altered.ravel(),minlength=10000)
    np.testing.assert_array_equal(hist,np.load(a/'Eight-exposure.npz')['actual'])
    yield 'F314',altered
    del altered,positions
    x=sibling.schedule(train)[1]
    assert stamp(x)==load(paths[327]/'setup.json')['training']
    yield 'F327',x[:,:,1].reshape(-1,64)


def reject(train,markers,lookup,chunk=1<<19):
    """A wildcard at the marker covers every possible intervention from the two panels."""
    hit=set()
    mask=np.zeros(10000,bool)
    mask[markers]=True
    windows=np.lib.stride_tricks.sliding_window_view(train,16,axis=-1)
    block=chunk if train.ndim==1 else max(1,chunk//windows.shape[1])
    for i in range(0,len(windows),block):
        x=windows[i:i+block]
        for p in (4,11):
            test=x[mask[x[...,p]]]
            if len(test):
                test[:,p]=10000
                keys=np.ascontiguousarray(test).view('V32').ravel().tolist()
                hit.update(k for k in keys if k in lookup)
    return hit


def select(pools,terms,hits):
    blocked=set()
    groups={}
    rng=np.random.default_rng(3582)
    for key,row in sorted(pools.items(),key=lambda item:(len(item[1]),item[0])):
        use=[]
        for i in rng.permutation(len(row)):
            item=row[i]
            if item.doc in blocked or masked(item.ids,item.pos) in hits:
                continue
            use.append(item)
            blocked.add(item.doc)
            if len(use)==12:
                break
        assert len(use)==12,(key,len(use))
        groups[key]=use
    return [groups[k,w,p][j] for k,words in enumerate(terms)
            for p in (4,11) for j in range(12) for w in words]


def render(panel,k):
    x=panel['ids'][k].reshape(1536,16)
    pos=np.repeat(POS,64)
    markers=panel['markers'][k]
    np.testing.assert_array_equal(x[np.arange(len(x)),pos],np.tile(markers,24))
    neutral=x.copy()
    neutral[np.arange(len(x)),pos]=panel['neutral'][k]
    donors=x[DONORS]
    edited=np.broadcast_to(donors,(64,768,16)).copy()
    edited[:,np.arange(len(donors)),pos[DONORS]]=markers[:,None]
    assert ((x!=neutral).sum(1)==1).all()
    assert np.all((edited!=donors).sum(2)<=1)
    np.testing.assert_array_equal(edited[:,np.arange(768),pos[DONORS]],np.tile(markers[:,None],(1,768)))
    return x,neutral,edited


def prepare(out,root):
    out.mkdir(parents=True,exist_ok=True)
    paths,hashes,tok,pieces,terms,markers,neutral,older=sources(root)
    pools,stats=collect(hashes,tok,pieces,terms,markers,older)
    all_rows=[r for v in pools.values() for r in v]
    lookup={masked(r.ids,r.pos) for r in all_rows}
    assert len(lookup)==len(all_rows)
    hits=set()
    records={}
    for name,seq in training(paths):
        found=reject(seq,np.r_[markers.ravel(),neutral],lookup)
        hits.update(found)
        hist=np.bincount(seq.reshape(-1),minlength=10000)
        assert np.all(hist[markers]>0)
        records[name]=dict(rejected=len(found),exposure=hist[markers].tolist())
        print(name,len(found),'overlaps',flush=True)
    rows=select(pools,terms,hits)
    assert len(set(r.doc for r in rows))==len(rows)==3072
    ids=np.array([r.ids for r in rows],'<u2').reshape(2,24,64,16)
    frame=dict(ids=ids,markers=markers,neutral=neutral,terms=terms)
    all_seen=set(older)
    for k in range(2):
        x,missing,edited=render(frame,k)
        batch=np.vstack((x,missing,edited.reshape(-1,16)))
        unique=set(map(bytes,batch))
        assert len(unique)==len(batch)-768 and unique.isdisjoint(all_seen)
        all_seen.update(unique)
        for i in range(0,len(batch),512):
            part=batch[i:i+512]
            texts=[b''.join(pieces[j] for j in seq).decode() for seq in part]
            rebuilt=tok.encode_batch_fast(texts,add_special_tokens=False)
            assert all(obj.ids==seq.tolist() for obj,seq in zip(rebuilt,part,strict=True))
    with (out/'panel.npz').open('xb') as f:
        np.savez(f,**frame)
    info=[dict(doc=r.doc,shard=r.shard,row=r.row,start=r.start,pos=r.pos,word=r.word,text=r.text)
          for r in rows]
    write(out/'rows.json',info)
    setup=dict(spec_sha256=digest(SPEC),code={k:digest(HERE/(k+'.py')) for k in MODULES},
               panel=digest(out/'panel.npz'),rows=digest(out/'rows.json'),scan=stats,training=records,
               candidate_count=len(all_rows),rejected=len(hits),
               support={str(k):len(v) for k,v in pools.items()})
    write(out/'source.json',setup)


if __name__=='__main__':
    assert __debug__
    prepare(*map(Path,sys.argv[1:]))
