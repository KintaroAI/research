"""F358. Audit the corpus, substitutions, saved key projections and metrics on CPU."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import re
import sys

import numpy as np
import action_panel as panel
from audit257 import digest,load
from audit325 import canonical,overlap_doc
from audit350 import check
from subword_categories import scan,boundary

same=np.testing.assert_array_equal


def source(out,root):
    paths,hashes,tok,pieces,terms,ids,neutral,older=panel.sources(root)
    info=load(out/'source.json')
    assert digest(out/'rows.json')==info['rows'] and digest(out/'panel.npz')==info['panel']
    rows=load(out/'rows.json')
    chosen={r['doc'] for r in rows}
    assert len(chosen)==len(rows)==3072
    names={f'data{i}.json' for i in (43,44,45)}
    jobs=[(name,sha,chosen) for name,sha in hashes.items() if name not in names]
    assert len(jobs)==47
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        assert sum(pool.map(overlap_doc,jobs))==0
    selected=defaultdict(list)
    for j,row in enumerate(rows):
        selected[f"data{row['shard']}.json"].append((j,row))
    assert set(selected)<=names
    all_ids=np.load(out/'panel.npz')['ids'].reshape(-1,16)
    for name,records in selected.items():
        assert digest(panel.BASE/name)==hashes[name]
        corpus=load(panel.BASE/name)
        for j,r in records:
            k=j//1536
            i=j%64
            pos=4 if j//768%2==0 else 11
            w=terms[k,i]
            assert r['pos']==pos and r['word']==w
            text=corpus[r['row']]['story'].strip()
            assert canonical(text)==r['doc']
            e=tok.encode(text)
            start=r['start']
            same(e.ids[start:start+16],all_ids[j])
            lo=e.offsets[start][0]
            hi=e.offsets[start+15][1]
            marker=e.offsets[start+pos]
            assert text[slice(*marker)]==' '+w
            assert text[lo:hi]==r['text'] and text[lo:hi].isascii()
            assert boundary(text,lo) and boundary(text,hi)
            prefix=re.findall(r'[a-z]+',text[lo:marker[0]].lower())
            assert prefix[-1] in panel.CUES[k]
            words=re.findall(r'[a-z]+',text[lo:hi].lower())
            assert [v for v in words if v in terms[k] or v==panel.NEUTRAL[k]]==[w]
            if w=='kind':
                assert not re.match(r'\s+of\b',text[marker[1]:hi].lower())
            mask=all_ids[j].copy()
            mask[pos]=10000
            assert bytes(mask) not in older
            older.add(bytes(mask))
        del corpus
    print('Reopened',len(rows),'distinct source stories and checked 47 excluded shards')
    lookup={}
    cases=[]
    for k,title in enumerate(('Verbs','Adjectives')):
        x=all_ids[1536*k:1536*(k+1)]
        copy=x.copy()
        places=np.array([4]*768+[11]*768)
        copy[np.arange(1536),places]=neutral[k]
        seq=[x]
        for word in ids[k]:
            row=copy.reshape(2,12,64,16)[:,:6].copy().reshape(-1,16)
            row[:384,4]=word
            row[384:,11]=word
            seq.append(row)
        seq.append(copy)
        block=np.concatenate(seq)
        z=np.load(out/(title+'-inputs.npz'))
        same(block,z['ids'])
        same(places,z['pos'])
        assert len(set(map(bytes,block)))==51456
        for i,raw in enumerate(block):
            key=bytes(raw)
            assert key not in older
            lookup[key]=i
        cases.append(dict(title=title,ids=block,terms=terms[k],markers=ids[k],pos=places))
    assert len(lookup)==102912
    for name,seq in panel.training(paths):
        result=scan(seq,np.r_[ids.ravel(),neutral],lookup)
        assert result['starts']==(seq.shape[-1]-15)*(1 if seq.ndim==1 else len(seq))
        assert not result['hits']
        counts=np.bincount(seq.ravel(),minlength=10000)[ids]
        same(counts,info['training'][name]['exposure'])
        assert counts.min()>0
        print(name,result)
    return cases


def projections(root,arm,markers,a):
    """Use explicit CPU layers and bound the FP16 rounding error per key element."""
    import torch
    import torch.nn.functional as F
    path=(root/('exp_00327/001_sibling' if arm=='Copy' else 'exp_00332/001_align'))
    weights=path/(arm+'.pt')
    assert digest(weights)==load(path/'verified.json')['training'][arm]['weights']
    state=torch.load(weights,map_location='cpu',weights_only=True)
    same(state['tree.base.table.weight'].numpy()[markers],a['table'])
    def args(j):
        return [state[f'key.{j}.{v}'] for v in ('weight','bias')]
    x=torch.from_numpy(a['raw']).float()
    x=F.layer_norm(x,(512,),*args(0))
    x=F.gelu(F.linear(x,*args(1)))
    y=F.layer_norm(F.linear(x,*args(3)),(128,),*args(4))
    np.testing.assert_allclose(y.numpy(),a['key'].astype('f4'),rtol=.0006,atol=.00005)


def centered(x):
    a=x.astype(float)
    a-=a.mean(axis=0,keepdims=True)
    return a / np.sqrt(np.sum(a*a,axis=1,keepdims=True))


def views(case,record):
    ids=case['ids']
    if record is None:
        alphabet='$^abcdefghijklmnopqrstuvwxyz'
        vector=np.zeros((64,len(alphabet)**2))
        for j,w in enumerate(case['terms']):
            text='^'+w+'$'
            for a,b in zip(text,text[1:]):
                vector[j,len(alphabet)*alphabet.index(a)+alphabet.index(b)]=1.
        yield 'Spelling',centered(vector[:,vector.sum(0)>0]),None
        for label,block in (('Natural',ids[:1536]),('Context',ids[-1536:])):
            x=np.zeros((24,64,10000),dtype='u1')
            for j,row in enumerate(block):
                x[j//64,j%64,row]=1
            yield 'Bag-'+label,centered(x.mean(0)),x
    else:
        yield 'Table',centered(record['table']),None
        for field,name in (('raw','Message-'),('key','Key-')):
            a=record[field]
            nat=a[:1536].astype(float).reshape(24,64,-1)
            hidden=a[-1536:].astype(float).reshape(24,64,-1)
            yield name+'Natural',centered(nat.mean(0)),nat
            yield name+'Context',centered(hidden.mean(0)),hidden
            yield name+'Change',None,nat-hidden
            x=np.asarray([part.astype(float).mean(0) for part in np.split(a[1536:-1536],64)])
            yield name+'Matched',centered(x),None


def episodic(blocks,record,scores,perms):
    votes=np.zeros((24,64,32))
    for j,x in enumerate(blocks):
        unit=centered(x)
        ab=unit[:32]@unit[32:].T
        for i,col in enumerate(np.concatenate((ab,ab.T))):
            hit=np.flatnonzero(col>=col.max()-1e-9)
            votes[j,i,hit]=1/len(hit)
    same(votes,record['votes'])
    hit=np.stack([v.reshape(64,8,4).sum(2)[np.arange(64),np.arange(64)//4%8]
                  for v in votes])
    np.testing.assert_allclose(hit,record['hit'])
    np.testing.assert_allclose(hit.mean(),scores['hit'])
    np.testing.assert_allclose(hit.reshape(2,-1).mean(1),scores['positions'])
    np.testing.assert_allclose(hit.reshape(24,2,8,4).mean((0,1,3)),scores['by_group'])
    np.testing.assert_allclose(hit.reshape(24,2,32).mean((0,2)),scores['by_bank'])
    weight=votes.sum(0)
    weight=weight[:32]+weight[32:].T
    same_class=perms[:,:32,None]==perms[:,None,32:]
    null=np.sum(weight*same_class,axis=(1,2))/(24*64)
    np.testing.assert_allclose(null,record['null'])
    np.testing.assert_allclose(np.percentile(null,99),scores['q99'])
    np.testing.assert_allclose(null.mean(),scores['null_mean'])
    assert scores['p']==(1+int((null>=hit.mean()-1e-12).sum()))/5001


def recount(out,root,case,row,order,perms):
    title=case['title']
    ids=case['ids']
    for arm,metrics in row['views'].items():
        stem=title+'-'+arm
        record=None
        if arm!='Lexical':
            record=dict(np.load(out/(stem+'.npz')))
            good=record['read']==ids[:-1536]
            counts=dict(intact=good[:1536].all(1).mean(),
                        word=good[np.arange(1536),case['pos']].mean(),
                        edited=good[1536:].all(1).mean(),
                        token=good[1536:].mean())
            assert counts==metrics['reads']
            projections(root,arm,case['markers'],record)
        for key,avg,rounds in views(case,record):
            if avg is not None:
                with np.load(out/(stem+'-'+key+'.npz')) as z:
                    np.testing.assert_allclose(z['data'],avg,rtol=1e-12,atol=1e-12)
                    same(z['order'],order)
                    check(z,metrics[key],perms)
                    np.testing.assert_allclose(z['null'].mean(),metrics[key]['null_mean'])
                    assert metrics[key]['p']==(1+int((z['null']>=metrics[key]['purity']).sum()))/5001
            if rounds is not None:
                with np.load(out/(stem+'-Single-'+key+'.npz')) as z:
                    episodic(rounds,z,metrics['single'][key],perms)
        print('recounted',title,arm)
    v=row['views']
    for part in ('Message','Key'):
        key=part+'-Matched'
        f=v['Paired'][key]
        read=v['Paired']['reads']
        checks=dict(purity=f['purity']>=.35,
                    better=all(f['purity']>=v[k][key]['purity']+.1-1e-12 for k in ('Copy','Unpaired')),
                    nearest=f['hit']>=.375,banks=min(f['by_bank'])>=.25,
                    breadth=sum(x>.125 for x in f['by_group'])>=6,
                    intact=min(read['edited'],read['intact'])>=.95)
        decision=('negative' if not all(checks.values()) else
                  'success' if f['purity']>f['q99'] else 'inconclusive')
        assert row[part.lower()]==dict(decision=decision,checks=checks)


def main(out,root):
    setup=load(out/'setup.json')
    s=load(out/'verified.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    assert setup['spec_sha256']==digest(panel.SPEC)
    assert setup['source']==digest(out/'source.json')
    assert all(digest(panel.HERE/(m+'.py'))==sha for m,sha in setup['code'].items())
    assert all(digest(out/(k+'.npz'))==sha for k,sha in s['raw'].items())
    rng=np.random.default_rng(3501)
    order=rng.permutation(64)
    permutations=np.column_stack([rng.permuted(np.tile(np.arange(32)//4,(5000,1)),axis=1)
                                     for _ in range(2)])
    for case in source(out,root):
        recount(out,root,case,s['panels'][case['title']],order,permutations)
    for k in ('message','key'):
        results={p[k]['decision'] for p in s['panels'].values()}
        verdict=next(v for v in ('negative','inconclusive','success') if v in results)
        assert verdict==s['results'][k]
    assert s['decision']==s['results']['key']
    print('All sources, substitutions, scores, projections and decisions confirmed.',s['results'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
