"""F363. Reopen sources, rescan all training streams and recount without the scorer."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import re
import sys

import numpy as np
from audit257 import digest,load
from audit325 import canonical,overlap_doc
from story_corpus import BASE
from subword_holdout import stems
from subword_categories import boundary
import sense_panel as panel
import sense_labels as labels

eq=np.testing.assert_array_equal
ARMS=('Copy','Unpaired','Paired')


def training_windows(x,markers,targets):
    count=0
    mask=np.zeros(10000,bool)
    mask[markers]=True
    stream=x.reshape(-1)
    for i in range(0,len(stream),1<<20):
        starts=i+np.flatnonzero(mask[stream[i:i+(1<<20)]])-7
        if x.ndim==2:
            starts=starts[starts%x.shape[1]<=x.shape[1]-16]
        starts=starts[(starts>=0)&(starts+16<=len(stream))]
        windows=stream[starts[:,None]+np.arange(16)]
        count+=len(windows)
        assert targets.isdisjoint(map(bytes,windows))
    return count


def corpus(out,root,rows):
    paths,hashes,tok,pieces,earlier,markers,old=panel.inputs(root)
    info=load(out/'source.json')
    assert info['marker']==markers and info['pool']==digest(out/'pool.json')==labels.POOL
    pool=load(out/'pool.json')
    accepted=set()
    for word,reviews in labels.REVIEW.items():
        for c,bits in enumerate(reviews):
            for r,keep in zip(pool[word][c],bits):
                assert r['cue']==c and r['word']==word
                if keep=='1':
                    accepted.add(r['rank'])
    assert len(rows)==len({r['rank'] for r in rows}&accepted)==256
    selected=defaultdict(list)
    docs={r['doc'] for r in rows}
    assert len(docs)==256 and docs.isdisjoint(earlier)
    for i,r in enumerate(rows):
        selected[r['shard']].append((i,r))
        assert r['cue']==i%2 and r['word']==rows[16*(i//16)]['word']
    subset={f'data{i}.json' for i in (43,44,45)}
    assert set(selected)<=subset
    jobs=[(k,h,docs) for k,h in hashes.items() if k not in subset]
    assert len(jobs)==47
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        assert sum(pool.map(overlap_doc,jobs))==0
    x=np.asarray([r['ids'] for r in rows],dtype='<u2')
    b=x.copy()
    b[:,7]=markers['turn']
    sets={}
    for name,records in selected.items():
        assert digest(BASE/name)==hashes[name]
        stories=load(BASE/name)
        for i,r in records:
            text=stories[r['row']]['story'].strip()
            assert canonical(text)==r['doc']
            seq=tok.encode(text)
            j=r['start']
            assert r['rank']==sha256(f"3631/{r['doc']}/{j+7}".encode()).hexdigest()
            lo=seq.offsets[j][0]
            hi=seq.offsets[j+15][1]
            assert text[lo:hi]==r['text'] and r['text'].isascii()
            assert boundary(text,lo) and boundary(text,hi)
            eq(x[i],seq.ids[j:j+16])
            assert x[i,7]==markers[r['word']]
            assert seq.offsets[j+7][0]-lo==r['offset']
            assert text[slice(*seq.offsets[j+7])]==' '+r['word']
            tokens=re.findall('[a-z]+',r['text'].lower())
            assert tokens.count(r['word'])==1 and 'turn' not in tokens
            tokens.remove(r['word'])
            sets[i]=set().union(*(stems(w) for w in tokens))
            for z in (x[i],b[i]):
                raw=b''.join(pieces[k] for k in z).decode()
                eq(tok.encode(raw).ids,z)
        del stories
    for i in range(0,256,4):
        for a in (i,i+1):
            for j in (i+2,i+3):
                assert not sets[a].intersection(sets[j])
    ids=np.concatenate((x,b))
    targets=set(map(bytes,ids))
    assert len(targets)==512 and targets.isdisjoint(old)
    for name,stream in panel.prior.training(paths):
        values=np.bincount(stream.ravel(),minlength=10000)
        assert info['training'][name]['exposure']=={w:values[k] for w,k in markers.items()}
        n=training_windows(stream,np.unique(ids[:,7]),targets)
        print(name,n,'potential matches, no repeats',flush=True)
    return ids


def projected(root,arm,fields):
    import torch
    import torch.nn.functional as F
    path=root/('exp_00327/001_sibling' if arm=='Copy' else 'exp_00332/001_align')
    weights=path/(arm+'.pt')
    assert digest(weights)==load(path/'verified.json')['training'][arm]['weights']
    state=torch.load(weights,map_location='cpu',weights_only=True)
    params=lambda j:[state[f'key.{j}.{n}'] for n in ('weight','bias')]
    x=torch.from_numpy(fields['Message']).float()
    expected=F.layer_norm(x,(512,),*params(0))
    expected=F.gelu(F.linear(expected,*params(1)))
    y=F.layer_norm(F.linear(expected,*params(3)),(128,),*params(4))
    np.testing.assert_allclose(fields['Key'].astype('f4'),y.numpy(),atol=.00005,rtol=.0006)


def sources(out,root,ids,checks):
    def sparse(x):
        z=np.zeros((256,10000),np.uint8)
        for i,row in enumerate(x):
            z[i,row]=1
        return z
    views={'Bag-Natural':sparse(ids[:256]),'Bag-Context':sparse(ids[256:]),
           'Previous':sparse(ids[:256,6:7]),'Marker':sparse(ids[:256,7:8])}
    for name in ARMS:
        z=dict(np.load(out/(name+'.npz')))
        projected(root,name,z)
        intact=(z['read']==ids).all(1).reshape(2,2,128).mean(2)
        assert intact.min()>=.95
        eq(intact,checks[name]['rates'])
        for k,v in z.items():
            assert sha256(v.tobytes()).hexdigest()==checks[name]['stamp'][k]
            if k=='read':
                continue
            views[name+'-'+k+'-Natural']=v[:256]
            views[name+'-'+k+'-Context']=v[256:]
            views[name+'-'+k+'-Change']=v[:256].astype(float)-v[256:]
    return views


def recount(samples,saved,metrics):
    votes=np.zeros((8,4,2,2,2))
    sims=np.zeros((8,4,2,2))
    hits=np.empty((8,4,2,2))
    for word,rows in enumerate(np.split(samples,8)):
        x=rows.astype(float)-rows.astype(float).mean(0)
        norm=np.sqrt((x*x).sum(1))
        x[norm>0]/=norm[norm>0,None]
        for g,z in enumerate(np.split(x,4)):
            for j,row in enumerate(z):
                bank,use=divmod(j,2)
                opt=z[2*(1-bank):2*(1-bank)+2]
                a=np.array([np.dot(row,b) for b in opt])
                if bank==0:
                    sims[word,g,use]=a
                winners=np.flatnonzero(a>=a.max()-1e-9)
                votes[word,g,bank,use,winners]=1./len(winners)
                hits[word,g,bank,use]=int(use in winners)/len(winners)
    eq(votes,saved['votes'])
    eq(hits,saved['hit'])
    np.testing.assert_allclose(sims,saved['sim'],atol=1e-12,rtol=1e-12)
    null=[]
    for signs in range(256):
        v=hits.copy()
        for j in range(8):
            if signs&(1<<j):
                v[j]=1-v[j]
        null.append(v.mean())
    eq(np.sort(saved['null']),sorted(null))
    assert metrics['p']==sum(x>=hits.mean() for x in null)/256
    assert metrics['rate']==hits.mean()
    eq(metrics['ways'],[hits[:,:,n,:].mean() for n in range(2)])
    eq(metrics['terms'],[x.mean() for x in hits])
    assert metrics['greater']==sum(x.mean()>.5 for x in hits)


def check(result):
    scores=result['views']
    assert scores['Marker']['rate']==.5
    assert scores['Bag-Natural']==scores['Bag-Context']
    for mode,criteria in result['results'].items():
        kind,view=mode.split('-')
        row=scores['Paired-'+mode]
        competitors={k:m['rate'] for k,m in scores.items() if k.count('-')<2}
        for arm in ('Copy','Unpaired'):
            for reading in (['Natural','Change'] if view=='Change' else ['Natural']):
                k='-'.join((arm,kind,reading))
                competitors[k]=scores[k]['rate']
        if view=='Change':
            for reading in ('Context','Natural'):
                k='Paired-'+kind+'-'+reading
                competitors[k]=scores[k]['rate']
        best=max(competitors.values())
        assert criteria['rival']==sorted(k for k,v in competitors.items() if v==best)
        gap=row['rate']-best
        assert gap==criteria['gap']
        gates=dict(total=row['rate']>=.625,directions=all(x>=.55 for x in row['ways']),
                   coverage=row['greater']>=6,margin=gap>=.05)
        assert gates==criteria['checks']
        assert criteria['decision']==('negative' if not all(gates.values()) else
               'inconclusive' if row['p']>.05 else 'success')


def main(out,root):
    setup=load(out/'setup.json')
    s=load(out/'verified.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    assert setup['spec_sha256']==digest(panel.SPEC)
    assert setup['source']==digest(out/'source.json') and setup['panel']==digest(out/'panel.json')
    assert all(digest(panel.HERE/(m+'.py'))==h for m,h in setup['code'].items())
    assert all(digest(out/(m+'.npz'))==h for m,h in s['raw'].items())
    rows=load(out/'panel.json')['rows']
    ids=corpus(out,root,rows)
    eq(ids,np.load(out/'inputs.npz')['ids'])
    views=sources(out,root,ids,setup['checks'])
    content=(out/'examples.html').read_text()
    assert digest(out/'examples.html')==s['page'] and content.count('<mark>')==256
    for i,label in enumerate(('Sense','Role')):
        result=s['panels'][label]
        assert result['terms']==[r['word'] for r in rows[i*128:i*128+128:16]]
        assert set(result['views'])==set(views)
        for k,x in views.items():
            with np.load(out/(label+'-'+k+'.npz')) as f:
                recount(x[128*i:128*(i+1)],f,result['views'][k])
        check(result)
        print('Recounted',label,len(views),'comparisons')
    assert s['decision']==s['panels']['Sense']['results']['Key-Natural']['decision']
    print('Sources, eligibility, scores and decisions confirmed.',s['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
