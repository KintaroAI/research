"""F363. Assemble source pools, then lock reviewed, disjoint sets."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import sys
import numpy as np

import action_panel as prior
from audit257 import digest,load
from story_corpus import BASE,canonical
from subword_holdout import exclude,stems,write
from subword_categories import boundary

HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00351-subword-homographs.json'
PIN='97fa5f886443466dcc1d1997b13c86095ea007bb708d188868f584592736641a'
MODULES=prior.MODULES+('sense_panel',)
WORDS=re.compile('[A-Za-z]+')
POS=7
NEUTRAL='turn'
CAP=64
# These cues retrieve possible readings only. The plan's senses govern manual acceptance.
CUES={
    'bow':('hair head dress lace gift present ribbon wrapped box tied tie knot shoe pink red yellow blue',
           'arrow arrows archery hunter hunt shoot shot target aim aimed string pulled fire practice'),
    'wave':('water sea surf beach ocean sand boat shore splash wet swam swim swimming waves',
            'hand hands smile smiled goodbye bye friend hello hi left gave happy back'),
    'match':('win won game soccer tennis play played team race ball fun finish teams lost sports',
             'fire lit light flame candle candles box burn burned wood hot stick struck spark'),
    'trunk':('tree branches leaves forest bark wood climb climbed bird nest branch',
             'elephant elephants long spray sprayed water nose eat peanuts lifted picked reach held swung'),
    'club':('friends join joined group members rules welcome games meet met secret party fun read book form',
            'stick swung hit ball golf hitting swing wood wooden struck hand carried held ground'),
    'line':('waited wait waiting turn people children kids standing stood stand long next front end ice',
            'drew draw drawn drawing paper picture paint painted pencil crayon pen marker straight red blue'),
    'crane':('bird sky birds fly flew flying wings feather feathers nest beak lake wing fish',
             'heavy lift lifted lifting truck building build blocks work workers machine construction operator wood'),
    'ring':('finger fingers hand shiny gold silver pretty beautiful wear jewelry diamond gave found box',
            'heard hear sound loud bell door doorbell phone telephone noise ears rang listen listening'),
    'ball':('kick kicked threw throw catch caught round red blue rolled roll bounce play playing game',
            'prince princess king queen dance danced dancing dress gown castle invited royal party shoes'),
    'spring':('flowers flower winter summer season warm sun sunny snow outside birds grew trees leaves',
              'bounce bounced jump jumped toy metal coil bouncy bouncing bed loose box'),
    'star':('sky night moon stars bright sun shining twinkle',
            'movie famous play actor show dancing singing stage perform'),
    'nail':('hand fingers finger toe toes nails polish hair paint painted pink cut trim hurt',
            'hammer wood wooden sharp wall board hit fix hole ground build stuck'),
    'bark':('tree leaves climb branch branches trunk wood stick rough brown',
            'heard dog puppy sound loud woof barked hear noise scary scared'),
}
ROLE=('brush','dance','dress','drink','fly','plant','run','watch','fish','play','jump','light')
DET=set('a an the this that his her my your our their its each one some another'.split())
MOD=set('to will may might do did does must can cannot should would could never please like love '
        'we you they i shall and then'.split())
NAMES=('Sense','Role')
ALL_WORDS=tuple(CUES)+ROLE
assert len(set(ALL_WORDS))==len(ALL_WORDS)==25


def slots(word,left,right):
    """Use whole-word cues in a visible window, without looking at a model."""
    before=WORDS.findall(left.lower())
    if not before:
        return None
    if word in CUES:
        if not set(before[-3:])&DET:
            return None
        context=(set(before)|set(WORDS.findall(right.lower())))-{word}
        matches=[bool(context&set(words.split())) for words in CUES[word]]
        if sum(matches)==1:
            return int(matches[1])
    else:
        if before[-1] in DET:
            return 0
        if before[-1] in MOD:
            return 1
    return None


def roots(row):
    return set().union(*(stems(w) for w in WORDS.findall(row['text'].lower()) if w!=row['word']))


def inputs(root):
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    paths,hashes,tok,pieces,_,_,_,olds=prior.sources(root)
    f=root/'exp_00358/001_actions'
    assert digest(f/'verified.json')==PIN
    report=load(f/'verified.json')
    assert digest(f/'setup.json')==report['setup']
    setup=load(f/'setup.json')
    assert digest(f/'source.json')==setup['source']
    assert digest(f/'rows.json')==load(f/'source.json')['rows']
    docs=[r['doc'] for r in load(f/'rows.json')]
    assert len(set(docs))==len(docs)==3072
    for title in prior.NAMES:
        key=title+'-inputs'
        path=f/(key+'.npz')
        assert digest(path)==report['raw'][key]
        olds.update(map(bytes,np.load(path)['ids']))
    marker={}
    for w in (*ALL_WORDS,NEUTRAL):
        v,=tok.encode(' '+w).ids
        assert pieces[v]==(' '+w).encode()
        marker[w]=v
    assert len(set(marker.values()))==len(marker)
    return paths,hashes,tok,pieces,docs,marker,olds


def variants(seq,turn):
    other=seq.copy()
    other[POS]=turn
    return [bytes(np.asarray(x,'<u2')) for x in (seq,other)]


def scan(train,marker,wanted):
    mask=np.zeros(10000,bool)
    mask[list(marker.values())]=True
    windows=np.lib.stride_tricks.sliding_window_view(train,16,axis=-1)
    step=(1<<19) if train.ndim==1 else 8192
    hits=set()
    for start in range(0,len(windows),step):
        w=windows[start:start+step]
        rows=w[mask[w[...,POS]]]
        keys=np.ascontiguousarray(rows).view('V32').ravel().tolist()
        hits.update(key for key in keys if key in wanted)
    return hits


def candidate(text,ids,start,pieces,tok,word,turn):
    seq=ids[start:start+16]
    if start<0 or len(seq)!=16:
        return
    raw=b''.join(pieces[k] for k in seq)
    if not raw.isascii() or seq.count(seq[POS])!=1 or turn in seq:
        return
    edge=(pieces[ids[start-1]][-1:] if start else b' ')+raw
    edge+=pieces[ids[start+16]][:1] if start+16<len(ids) else b' '
    if not edge.isascii() or not boundary(edge.decode(),1) or not boundary(edge.decode(),1+len(raw)):
        return
    snippet=raw.decode()
    offset=sum(len(pieces[k]) for k in seq[:POS])
    end=offset+1+len(word)
    if not boundary(snippet,end) or snippet[offset:end]!=' '+word:
        return
    words=WORDS.findall(snippet.lower())
    if words.count(word)!=1 or NEUTRAL in words:
        return
    kind=slots(word,snippet[:offset],snippet[end:])
    if kind is None or tok.encode(snippet).ids!=seq:
        return
    edited=seq.copy()
    edited[POS]=turn
    neutral=snippet[:offset]+' '+NEUTRAL+snippet[end:]
    if tok.encode(neutral).ids!=edited:
        return
    assert snippet in text
    return dict(word=word,cue=kind,text=snippet,offset=offset,start=start,ids=seq)


def collect(hashes,tok,pieces,docs,marker,olds):
    keep={f'data{i}.json' for i in prior.SOURCES}
    other={k:v for k,v in hashes.items() if k not in keep}
    assert len(other)==47
    seen=exclude(dict(prior=docs,excluded=other))
    turn=marker[NEUTRAL]
    ids_to_words={marker[w]:w for w in ALL_WORDS}
    rows=[]
    records={}
    for name in sorted(keep):
        assert digest(BASE/name)==hashes[name]
        corpus=load(BASE/name)
        count=Counter()
        for start in range(0,len(corpus),512):
            batch=[]
            for i,item in enumerate(corpus[start:start+512],start):
                text=item['story'].strip()
                doc=canonical(text)
                count['seen']+=1
                if doc in seen:
                    count['excluded']+=1
                    continue
                seen.add(doc)
                batch.append((text,doc.hex(),i))
            encoded=tok.encode_batch_fast([x[0] for x in batch],add_special_tokens=False)
            for (text,doc,i),z in zip(batch,encoded,strict=True):
                ids=z.ids
                for j,value in enumerate(ids):
                    if value not in ids_to_words:
                        continue
                    item=candidate(text,ids,j-POS,pieces,tok,ids_to_words[value],turn)
                    if item is None or any(k in olds for k in variants(item['ids'],turn)):
                        continue
                    rank=sha256(f'3631/{doc}/{j}'.encode()).hexdigest()
                    rows.append(dict(**item,rank=rank,shard=name,doc=doc,row=i))
                    count['candidate']+=1
        del corpus
        records[name]=dict(count)
        print(name,records[name],flush=True)
    return rows,records


def pool(out,root):
    out.mkdir(parents=True,exist_ok=True)
    paths,hashes,tok,pieces,docs,marker,olds=inputs(root)
    rows,records=collect(hashes,tok,pieces,docs,marker,olds)
    wanted={k for r in rows for k in variants(r['ids'],marker[NEUTRAL])}
    hits=set()
    training={}
    for name,seq in prior.training(paths):
        x=scan(seq,marker,wanted)
        hits.update(x)
        freq=np.bincount(seq.reshape(-1),minlength=10000)
        counts={w:int(freq[k]) for w,k in marker.items()}
        assert min(counts.values())>0
        training[name]=dict(hits=len(x),exposure=counts)
        print(name,len(x),'overlap',flush=True)
    # Rare tentative uses get first choice of a source document.
    grouped={w:[[],[]] for w in ALL_WORDS}
    for r in rows:
        if all(k not in hits for k in variants(r['ids'],marker[NEUTRAL])):
            grouped[r['word']][r['cue']].append(r)
    used=set()
    pools={w:[[],[]] for w in ALL_WORDS}
    cells=[(len(rows),w,i,rows) for w,groups in grouped.items() for i,rows in enumerate(groups)]
    for _,w,i,batch in sorted(cells):
        kept=pools[w][i]
        for r in sorted(batch,key=lambda z:z['rank']):
            key=prior.masked(r['ids'],POS)
            if key in used or r['doc'] in used:
                continue
            used.update((key,r['doc']))
            kept.append(r)
            if len(kept)==CAP:
                break
    print({w:list(map(len,z)) for w,z in pools.items()},flush=True)
    write(out/'pool.json',pools)
    write(out/'source.json',dict(spec_sha256=digest(SPEC),pool=digest(out/'pool.json'),
          code={m:digest(HERE/(m+'.py')) for m in MODULES},f358=PIN,marker=marker,
          records=records,training=training))


def quartet(rows,left,right):
    """Find a set in the given order with every cross-bank pair disjoint."""
    for a in left:
        for b in right:
            group=rows[a]|rows[b]
            def eligible(indices):
                return next((j for j in indices if j not in (a,b) and not group&rows[j]),None)
            c,d=eligible(left),eligible(right)
            if c is not None and d is not None:
                return a,b,c,d


def choose(candidates,review):
    assert len(candidates)==len(review)==2
    accepted=[]
    side=[]
    for rows,bits in zip(candidates,review):
        assert len(bits)<=len(rows) and set(bits)<={'0','1'}
        good=[r for r,bit in zip(rows,bits) if bit=='1']
        side.append(list(range(len(accepted),len(accepted)+len(good))))
        accepted.extend(good)
    if min(map(len,side))<8:
        return []
    contexts=list(map(roots,accepted))
    rng=np.random.default_rng(3632)
    for _ in range(128):
        left,right=(rng.permutation(group).tolist() for group in side)
        selected=[]
        for _ in range(4):
            group=quartet(contexts,left,right)
            if group is None:
                break
            for j in group:
                selected.append(accepted[j])
                (left if j in left else right).remove(j)
        if len(selected)==16:
            return selected
    return []


def prepare(out,root):
    import sense_labels as labels
    info=load(out/'source.json')
    assert info['spec_sha256']==digest(SPEC)
    assert all(digest(HERE/(m+'.py'))==h for m,h in info['code'].items())
    assert labels.POOL==digest(out/'pool.json')==info['pool']
    pools=load(out/'pool.json')
    rows=[]
    summary={}
    for title,order in zip(NAMES,(CUES,ROLE)):
        kept=[]
        for w in order:
            bits=labels.REVIEW[w]
            cases=choose(pools[w],bits)
            summary[w]=dict(pool=list(map(len,pools[w])),reviewed=list(map(len,bits)),
                            accepted=[s.count('1') for s in bits],used=len(cases))
            if cases:
                kept.append(w)
                rows.extend(cases)
                if len(kept)==8:
                    break
            else:
                assert (any(len(g)<8 for g in pools[w]) or
                        any(len(x)==len(g) and x.count('1')<8 for x,g in zip(bits,pools[w])) or
                        list(map(len,bits))==list(map(len,pools[w])))
        print(title,kept,flush=True)
        assert len(kept)==8
    assert len(rows)==len({r['doc'] for r in rows})==256
    assert set(summary)==set(labels.REVIEW)
    assert all(r['cue']==j%2 for j,r in enumerate(rows))
    for j in range(0,len(rows),4):
        a,b,c,d=map(roots,rows[j:j+4])
        assert not (a|b)&(c|d)
    write(out/'panel.json',dict(rows=rows,summary=summary,annotations=digest(HERE/'sense_labels.py')))


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('pool','prepare')
    {'pool':pool,'prepare':prepare}[sys.argv[1]](*map(Path,sys.argv[2:]))
