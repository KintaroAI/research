"""F330. Rebuild the source and model evidence and independently score the interventions."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer

from audit257 import load,digest
from audit309 import identity,find_hits
from story_corpus import BASE
from subword_referent import paths,RECORDS,SOURCE,SPEC

NEW=('bus ship bike airplane jacket sweater scarf shoe trumpet flute bell whistle '
     'sofa desk bench shelf cookie muffin pie pastry thunder lightning breeze cloud '
     'father mother aunt uncle plate cup mug napkin').split()
OLD=('car truck train boat hat coat dress shirt piano guitar violin drum chair table bed couch '
     'bread cake sandwich pizza rain snow wind storm brother sister mommy grandma spoon bowl fork knife').split()
RNG=np.random.default_rng(3101)
DRAWS=np.column_stack([RNG.choice(np.arange(i,48,2),size=(5000,24)) for i in (0,1)])
ROW=np.arange(768)
CLASS=ROW%8


def close(a,b,tol=1e-11):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol,equal_nan=False)


def audit_panel(out,p,cfg):
    assert cfg['words']==NEW and cfg['familiar']==OLD
    assert cfg['spec_sha256']==digest(SPEC)
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for k,fp in cfg['code'].items():
        assert digest(Path(__file__).with_name(k+'.py'))==fp
    assert SOURCE==digest(p[235]/'setup.json')
    for n,h in RECORDS.items():
        assert digest(p[n]/'verified.json')==h
    assert cfg['panel']==digest(out/'panel.npz') and cfg['review']==digest(out/'review.txt')
    d=dict(np.load(out/'panel.npz'))
    tok=Tokenizer.from_file(str(p[257]/'tokenizer.json'))
    docs=set(d['doc'].flat)
    assert len(docs)==len(set(d['text'].flat))==768
    source=load(p[235]/'setup.json')['selection']
    hashes={**source['shards'],**source['excluded']}
    banned=set(NEW+OLD)
    plural=dict(bus='buses',scarf='scarves',bench='benches',shelf='shelves',pastry='pastries',
                dress='dresses',mommy='mommies',knife='knives',sandwich='sandwiches',couch='couches')
    banned=banned|{plural.get(w,w+'s') for w in banned}|{'scarfs'}
    assert set(d['shard'].flat)<={46,47,48}
    for shard in range(50):
        name=f'data{shard:02d}.json'
        assert digest(BASE/name)==hashes[name]
        stories=load(BASE/name)
        if shard not in (46,47,48):
            assert docs.isdisjoint(identity(x['story']) for x in stories)
        else:
            for k in zip(*np.where(d['shard']==shard),strict=True):
                excerpt=d['text'][k]
                text=stories[d['row'][k]]['story'].strip()
                assert d['doc'][k]==identity(text)
                start=d['start'][k]
                parts=tok.encode(text)
                piece=parts.ids[start:start+16]
                assert piece==d['ids'][k].tolist()==tok.encode(str(excerpt)).ids
                assert tok.decode(piece)==excerpt and d['offset'][k]==parts.offsets[start][0]
                pos=d['pos'][k]
                target=NEW[4*k[2]+d['word'][k]]
                assert pos==(4,11)[sum(k[:2])%2] and tok.decode([piece[pos]])==' '+target
                assert [w for w in re.findall('[a-z]+',excerpt.lower()) if w in banned]==[target]
        del stories
    for group in range(8):
        for side in (0,1):
            pairs=d['word'][side::2,:,group]
            assert Counter(map(tuple,pairs))=={(i,j):2 for i in range(4) for j in range(4) if i!=j}
    base=d['ids'].reshape(768,16)
    training=find_hits(p[257],p[281],base)
    assert training==cfg['history'][-1]['training'] and not any(a['hits'] for a in training.values())
    edits=[base]
    for word in ['thing']+NEW+OLD:
        token,=tok.encode(' '+word).ids
        edited=base.copy()
        edited[ROW,d['pos'].ravel()]=token
        edits.append(edited)
    assert len(set(map(bytes,edits[1])))==768
    edits=np.stack(edits)
    assert sha256(edits.tobytes()).hexdigest()==cfg['edits']
    return edits


def unpack(wire):
    assert wire.dtype==np.uint8 and wire.shape[-1]==18
    flat=wire.reshape(-1,18)
    array=np.empty((len(flat),16),dtype='i4')
    for i,packet in enumerate(flat):
        number=int.from_bytes(packet,'little')
        array[i]=[(number>>(j*9))&511 for j in range(16)]
    assert np.all(np.diff(array,axis=1)>0)
    return array.reshape(-1,768,16)


def addresses(f326,arm,ids,payload):
    prior=load(f326/'verified.json')['raw']
    for key in (arm,arm+'-weights'):
        assert digest(f326/(key+'.npz'))==prior[key]
    with np.load(f326/(arm+'.npz')) as z:
        support=unpack(z['wire16'][0])[0]
    hist=np.array([np.bincount(support[g::8].ravel(),minlength=512) for g in range(8)])
    ids_for_group=[int(np.argmax(7*hist[i]-np.delete(hist,i,0).sum(0))) for i in range(8)]
    with np.load(f326/(arm+'-weights.npz')) as weights:
        table=weights['table'].astype('f8')
        weight=weights['idf'].astype('f8')
        projection=weights['linear'].astype('f8')
    address=unpack(payload['wire'])
    assert address.shape==(66,768,16)
    rows=payload['rows']
    assert (np.diff(rows)>0).all() and np.all((rows>=0)&(rows<66*768))
    assert payload['exceptions'].shape==(len(rows),512)
    for v,batch in enumerate(ids):
        # Independent FP64 reconstruction. Use saved FP32 scores only at close decisions.
        w=weight[batch]
        pooled=(table[batch]*w[...,None]).sum(1)/w.sum(1,keepdims=True)
        result=pooled@projection.T
        result-=result.mean(1,keepdims=True)
        result/=np.sqrt((result**2).mean(1,keepdims=True))
        use=np.where(rows//768==v)[0]
        if len(use):
            fp=payload['exceptions'][use]
            ix=rows[use]%768
            close(fp,result[ix],2e-5)
            sorted_scores=np.sort(fp,axis=1)
            assert np.all(sorted_scores[:,-16]-sorted_scores[:,-17]<4e-5)
            result[ix]=fp
        selected=np.lexsort((np.broadcast_to(np.arange(512),result.shape),-result))[:,:16]
        np.testing.assert_array_equal(address[v],np.sort(selected,axis=-1))
    return ids_for_group,address


def interval(actual,expected):
    values=actual.reshape(48,-1).mean(-1)
    close(values,expected['episodes'])
    close(values.mean(),expected['estimate'])
    close(np.percentile(values[DRAWS].mean(1),[2.5,97.5]),expected['ci95'])
    if 'directions' in expected:
        close(actual.reshape(48,2,8).mean((0,2)),expected['directions'])
        close(actual.reshape(96,8).mean(0),expected['families'])


def retrieval(sets,remove=()):
    deleted=set(remove)
    output=[]
    for i,a in enumerate(sets):
        start=(i^8)//8*8
        scores=[len((a-deleted)&b) for b in sets[start:start+8]]
        best=max(scores)
        output.append(int(scores[i%8]==best)/scores.count(best))
    return np.array(output)


def score(v,chosen,address):
    assert chosen==v['selected']
    counts=Counter(map(int,address[0].ravel()))
    queue=sorted(set(chosen),key=lambda j:(-counts[j],j))
    matched={}
    for marker in queue:
        order=sorted((abs(counts[k]-counts[marker]),k) for k in range(512)
                     if k not in queue and k not in matched.values())
        matched[marker]=order[0][1]
    controls=[matched[k] for k in chosen]
    assert controls==v['controls']
    assert [counts[k] for k in chosen]==v['counts']
    assert [counts[k] for k in controls]==v['control_counts']
    mismatch=sum(abs(counts[k]-counts[matched[k]]) for k in queue)/(len(queue)*768)
    close(mismatch,v['mismatch'])
    flags=np.stack([np.any(address==token,axis=2) for token in chosen],axis=2)
    n=flags.sum(2)
    # If no indicator fires there are eight tied scores.
    weights=np.where((n==0)[...,None],1/8,flags/np.maximum(n,1)[...,None])
    tr=weights[:2,ROW,CLASS]
    table=v['classification']
    for i,name in enumerate(('natural','neutral')):
        interval(tr[i],table[name])
    for base,tag in ((2,'fresh'),(34,'familiar')):
        hits=np.stack([weights[base+j,:,j//4] for j in range(32)])
        interval(hits.mean(0),table[tag])
        close(hits.mean(1),table[tag]['by_word'])
        close(flags[base:base+32].sum(1).T/768,v['response'][tag])
    for group,profile in enumerate(v['relevance']):
        bits=flags[:,:,group]
        pos=int(bits[0,group::8].sum())
        neg=int(bits[0].sum())-pos
        assert pos==profile['positive'] and neg==profile['other']
        neutral=int(bits[1].sum())
        rates=bits[2:34].sum(1)
        related=rates[4*group:4*group+4]
        other=int(rates.sum()-related.sum())
        close(neutral/768,profile['neutral'])
        close(other/(28*768),profile['unrelated'])
        decisions=[(int(x)>neutral and 28*int(x)>other) for x in related]
        assert decisions==profile['lifts']
        assert (sum(decisions)>=3 and pos/96>neg/672)==profile['transfer']
    rows=list(map(set,address[0]))
    measures=dict(intact=retrieval(rows),neutral=retrieval(list(map(set,address[1]))),
                  selected=retrieval(rows,chosen),control=retrieval(rows,controls))
    for name,series in measures.items():
        interval(series,v['retrieval'][name])
    for j,item in enumerate(v['single']):
        close(retrieval(rows,[chosen[j]])[j::8].mean(),item['selected'])
        close(retrieval(rows,[controls[j]])[j::8].mean(),item['control'])
    return tr,measures


def main(out,root):
    cfg,result=load(out/'setup.json'),load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    p=paths(root)
    ids=audit_panel(out,p,cfg)
    panel={}
    searches={}
    for arm in ('Initial','Rotated','Adjacent'):
        path=out/(arm+'.npz')
        assert digest(path)==result['raw'][arm]
        with np.load(path) as f:
            selected,keys=addresses(p[326],arm,ids,dict(f))
        assert cfg['selected'][arm]==selected
        panel[arm],searches[arm]=score(result['views'][arm],selected,keys)
        print('F330 recounted',arm)
    tr=panel['Adjacent']
    s=searches['Adjacent']
    gaps=dict(neutral=tr[0]-tr[1],deletion=s['intact']-s['selected'],matched=s['control']-s['selected'],
              Initial=tr[0]-panel['Initial'][0],Rotated=tr[0]-panel['Rotated'][0])
    for name,series in gaps.items():
        interval(series,result['gaps'][name])
    arm=result['views']['Adjacent']
    families=sum(v['transfer'] for v in arm['relevance'])
    assert result['families']==families
    rules=dict(breadth=families>=4)
    for name in ('natural','fresh'):
        rules[name]=arm['classification'][name]['ci95'][0]>.125
    for name in ('neutral','Initial','Rotated'):
        rules[name]=result['gaps'][name]['ci95'][0]>0
    utility={k:result['gaps'][k]['ci95'][0]>0 for k in ('deletion','matched')}
    utility['level']=arm['retrieval']['intact']['ci95'][0]>.125
    assert result['transfer']==rules and result['use']==utility
    assert result['balanced']==(arm['mismatch']<=.02)
    decision='negative'
    if all(rules.values()):
        if arm['mismatch']>.02:
            decision='inconclusive'
        elif all(utility.values()):
            decision='success'
    assert result['decision']==decision
    print('F330 independent source, packet and intervention recount passed',decision)


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
