"""F290. Independent CPU recount from physical words, packets and retrieved text."""
from functools import lru_cache
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer

from audit257 import digest,load
from audit286 import close,decode,spread,usage
from story_corpus import BASE,canonical
from subword_holdout import BANK,stems,UNSAFE
from natural_gallery import STRICT

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00278-subword-neighbors.json'
COMPACT = {a+str(n):a for a in ('Next','Synopsis') for n in (3,12,48)}
LEX = ('Words','Trigram','Aligned','Frequency')
ARMS = ('Next','Synopsis','Shift')
QUERY = np.arange(336)
OPPOSITE = (QUERY//8*8+4*(1-QUERY//4%2))[:,None]+np.arange(4)


def check_panel(data,f257,f268,f278,f281):
    ids = data['ids']
    assert ids.shape==(11,336,16) and ids.dtype==np.uint16 and ids.max()<10000
    bank = load(f268/'verified.json')['report']
    anchors = [bank[i][j%8] for j,i in enumerate(data['src'])]
    bad = {r['doc'] for groups in load(f278/'verified.json')['records'].values()
           for g in groups for r in g['rows']}
    assert len({a['doc'] for a in anchors}-bad)==336
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    for name,h in load(f268/'setup.json')['shards'].items():
        assert digest(BASE/name)==h
        stories = load(BASE/name)
        for j,a in enumerate(anchors):
            if a['shard']!=name:
                continue
            text = stories[a['index']]['story'].strip()
            assert canonical(text).hex()==a['doc']
            i = a['start']-data['left'][j]
            enc = tok.encode(text)
            np.testing.assert_array_equal(ids[0,j],enc.ids[i:i+16])
            assert text[enc.offsets[i][0]:enc.offsets[i+15][1]]==data['text'][j]
        del stories
    contexts = []
    marker = [tok.encode(' '+w).ids[0] for w in BANK]
    pet, = tok.encode(' pet').ids
    cues = np.array([tok.encode(' One day '+k+' went to the park.').ids for k in ('Lily','Tom','Tim','Lucy','Ben')])
    permute,actor = [np.random.default_rng(k) for k in (2902,2903)]
    for j,(a,k) in enumerate(zip(anchors,data['pos'],strict=True)):
        assert a['marker']==BANK[j%8] and k==a['pos']+data['left'][j]
        if j<160:
            assert data['src'][j] in STRICT
        assert k//8==(j//8+j//4%2)%2 and k==data['pos'][j//4*4]
        np.testing.assert_array_equal(ids[0,j,data['left'][j]:data['left'][j]+8],a['ids'])
        words = re.findall('[a-z]+',data['text'][j].casefold())
        assert not set(words)&UNSAFE and [w for w in words if w in BANK]==[a['marker']]
        contexts.append(set().union(*(stems(w) for w in words if w not in BANK)))
        chosen = [marker[j%8],pet,marker[j%8],marker[(j+4)%8],*marker[(j//4%2)*4:(j//4%2+1)*4]]
        np.testing.assert_array_equal(ids[:8,j,k],chosen)
        row = np.arange(16)!=k
        np.testing.assert_array_equal(ids[2,j,row],permute.permutation(ids[0,j,row]))
        assert np.all(ids[[0,1,3,4,5,6,7],j][:,row]==ids[0,j,row])
        if j%8==0:
            order = actor.permutation(4)
        for m,c in enumerate([order[j%4],order[(j+j//4%2)%4],4],8):
            pair = ids[m,j].reshape(2,8)
            np.testing.assert_array_equal(pair[k//8],a['ids'])
            np.testing.assert_array_equal(pair[1-k//8],cues[c])
    assert len(set(map(bytes,ids[1])))==336
    for j,terms in enumerate(contexts):
        for g in range(42):
            first = g*8+4*(1-j//4%2)
            allow = j//8%2==g%2 and all(terms.isdisjoint(b) for b in contexts[first:first+4])
            assert allow==data['pool'].reshape(336,42)[j,g]
    wanted = {np.asarray(a['ids'],dtype='<u2').tobytes() for a in anchors}
    def scan(x):
        for k in (3,6):
            i,j = np.nonzero(np.isin(x[:,k:x.shape[1]-7+k],marker))
            assert wanted.isdisjoint(map(bytes,x[i[:,None],j[:,None]+np.arange(8)]))
    with np.load(f281/'pairs.npz') as f:
        scan(f['Synopsis'].reshape(-1,16))
        scan(np.concatenate([f['Passage'],f['Next']],axis=2).reshape(-1,80))
    train = np.memmap(f257/'train.bin',dtype='<u2',mode='r')
    for i in range(0,len(train)-7,1<<22):
        scan(train[i:i+(1<<22)+7][None])


@lru_cache(maxsize=2)
def draw(n):
    rng = np.random.default_rng(2901)
    return np.hstack([rng.choice(np.arange(i,n,2),size=(5000,n//2)) for i in (0,1)])


def estimate(x,record):
    close(x,record['episodes'])
    close(np.mean(x),record['estimate'])
    close(np.percentile(x[draw(len(x))].mean(axis=1),[2.5,97.5]),record['ci95'])


def selection(values,records,available=None):
    a = values.reshape(len(values),-1,4)
    winners = a>=a.max(2,keepdims=True)-1e-9
    weights = winners/winners.sum(2,keepdims=True)
    hits = weights[np.arange(len(a)),:,np.arange(len(a))%4]
    x = hits.mean(1).reshape(-1,2,4)
    for title,n in [('strict',20),('full',42)]:
        row = records[title]
        y = x[:n]
        estimate(y.mean((1,2)),row)
        close(y.mean((0,2)),row['directions'])
        close(y.mean((0,1)),row['families'])
        close([y[::2].mean(),y[1::2].mean()],row['orientations'])
        assert row['strict']==(hits[:8*n]==1).sum() and row['ties']==(winners[:8*n].sum(2)>1).sum()
        if available is not None:
            avail = available.reshape(-1,2,4)[:n,::-1]
            joint = y*avail
            estimate(joint.mean((1,2)),row['joint'])
            estimate((joint-avail/4).mean((1,2)),row['joint_gain'])
            close(avail.mean()/4,row['uniform'])
            w = weights[:8*n].reshape(n,2,4,4)
            close(w.mean((0,1)),row['confusion'])
            rates = [np.mean([w[:,0,np.arange(4),list(p)],w[:,1,list(p),np.arange(4)]])
                     for p in permutations(range(4))]
            close(rates,row['mapping'])
            assert row['rank']==1+sum(v>rates[0]+1e-9 for v in rates)
    return x.mean((1,2))


def pooled(matrix,panel,report,nearest):
    allowed = panel['pool'].reshape(336,42)
    for title,n in [('strict',20),('full',42)]:
        per = []
        for i in range(8*n):
            idx = np.flatnonzero(allowed[i,:n])[:,None]*8+4*(1-i//4%2)+np.arange(4)
            order = sorted(idx.ravel(),key=lambda j:-matrix[i,j])
            if n==42:
                np.testing.assert_array_equal(order[:5],nearest[i])
            v = matrix[i,order]
            hits = np.array(order)%4==i%4
            row = []
            for k in (1,5):
                cutoff = v[k-1]
                above = v>cutoff+1e-9
                tie = abs(v-cutoff)<=1e-9
                row.append((hits[above].sum()+hits[tie].mean()*(k-above.sum()))/k)
            per.append(row)
        for name,values in zip(('p1','p5'),np.array(per).T,strict=True):
            estimate(values.reshape(n,8).mean(1),report[title]['pool'][name])


def lexical(name,panel,freq):
    x = panel['ids'][0]
    if name=='Frequency':
        f = np.log1p(freq[x[QUERY,panel['pos']]])
        return -abs(f[:,None]-f[None,:])
    if name=='Aligned':
        return np.equal(x[:,None],x[None,:]).mean(-1)
    rows = [v.casefold() for v in panel['text']]
    sets = [set(re.findall('[a-z]+',s)) if name=='Words' else {s[j:j+3] for j in range(len(s)-2)}
            for s in rows]
    return np.array([[len(a&b)/len(a|b) for b in sets] for a in sets])


def check_view(out,k,info,panel,available,f286,centers,freq):
    rec = info['views'][k]
    a = dict(np.load(out/(k+'.npz')))
    if k in LEX:
        sim = lexical(k,panel,freq)
    else:
        wire = a['wire']
        if k in COMPACT:
            arm = COMPACT[k]
            path = f286/f'{arm}-Fit{wire.shape[1]*8}-dict.f16'
            assert digest(path)==load(f286/'verified.json')['raw'][path.name]
            book = np.fromfile(path,dtype='<f2').reshape(wire.shape[1]*2//3,4096,-1)
            with np.load(out/(arm+'.npz')) as parent:
                z = parent['wire'].view('<f2').astype(float)-parent['center']
                z /= np.linalg.norm(z,axis=1,keepdims=True)
            x,codes = decode(wire,z,book,None)
            usage(codes[:336],rec['spread']['occupancy'])
            vectors = x
        else:
            assert sha256(a['center']).hexdigest()==centers[k]
            x = wire.view('<f2').astype(float) if wire.dtype==np.uint8 else wire.astype(float)
            z = x-a['center']
            vectors = z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-30)
        spread(wire[:336].view('u1'),x[:336],rec['spread'])
        y = vectors.reshape(-1,336,vectors.shape[1])
        sim = y[0]@y[0].T
        if len(y)>1:
            def cross(i,j):
                return np.einsum('id,ijd->ij',y[i],y[j][OPPOSITE])
            for name,i in [('neutral',1),('scramble',2),('same',3),('fixed',4),
                           ('name_match',8),('name_rotate',9),('name_constant',10)]:
                values = np.stack([cross(0,j) for j in range(4,8)],axis=-1) if name=='fixed' else (
                         cross(0 if name=='same' else i,i))
                close(values,a[name].reshape(values.shape))
                selection(values,{s:rec[s][name] for s in ('strict','full')})
            for s in ('strict','full'):
                for field,u,v in [('over_neutral','intact','neutral'),('name_effect','name_match','name_rotate')]:
                    estimate(np.array(rec[s][u]['episodes'])-rec[s][v]['episodes'],rec[s][field])
    close(sim,a['sim'])
    values = sim[QUERY[:,None],OPPOSITE]
    close(values,a['intact'].reshape(336,4))
    pooled(sim,panel,rec,a['nearest'])
    return selection(values,{s:rec[s]['intact'] for s in ('strict','full')},available)


def examples(out,panel,decoded,f257):
    pieces = [bytes.fromhex(v) for v in load(f257/'pieces.json')]
    restored = [b''.join(pieces[i] for i in row).decode(errors='replace') for row in decoded]
    def check(field,i):
        assert field['row']==i and field['family']==BANK[i%8] and field['text']==panel['text'][i]
        assert field['F263']==restored[i] and field['intact']==np.array_equal(decoded[i],panel['ids'][0,i])
    keys = ('Mean','FixedNext','FixedSynopsis','Next','Synopsis','Shift',*COMPACT)
    done = set()
    with (out/'neighbors.jsonl').open() as f:
        for start in range(len(keys)):
            for i in range(336):
                r = json.loads(f.readline())
                if i==0:
                    name = r['key']
                    assert name not in done and name in keys
                    done.add(name)
                    with np.load(out/(name+'.npz')) as a:
                        sim,idx = a['sim'],a['nearest']
                assert r['key']==name
                check(r['query'],i)
                for neighbor,j in zip(r['nearest'],idx[i],strict=True):
                    check(neighbor,j)
                    assert neighbor['cosine']==sim[i,j]
        assert not f.read()


def audit(out,f257,f263,f268,f278,f281,f283,f284,f286):
    cfg = load(out/'setup.json')
    info = load(out/'verified.json')
    assert info==load(out/'scores.json') and info['setup']==digest(out/'setup.json')
    plan = load(SPEC)
    assert cfg['spec_sha256']==digest(SPEC) and digest(SPEC.with_suffix('.md'))==plan['plan_sha256']
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for g,v in zip(plan['input']+plan['control']+plan['measurement'],cfg['observations'],strict=True):
        assert g['group']==v['group'] and g['metric']==v['metric'] and g['min_count']<=v['count']
        assert g['op']=='==' and v['value']==g['limit']==0
    for n,path in zip((257,263,268,278,281,283,284,286),(f257,f263,f268,f278,f281,f283,f284,f286),strict=True):
        assert cfg[f'f{n}']==digest(path/'verified.json')
    for k,h in info['raw'].items():
        assert digest(out/(k+'.npz'))==h
    assert info['examples']==digest(out/'neighbors.jsonl') and info['dictionary_bytes']==4194304
    assert digest(f263/'Mean.pt')==load(f263/'verified.json')['updates']['Mean']['weights']
    assert digest(f283/'maps-8192.pt')==load(f283/'verified.json')['training']['weights']['8192']
    for name in ARMS:
        assert digest(f284/(name+'.pt'))==load(f284/'verified.json')['training'][name]['weights']
    assert digest(f281/'pairs.npz')==load(f281/'verified.json')['raw']
    train = load(f257/'verified.json')['splits']['train']
    assert digest(f257/'train.bin')==train['sha']
    panel = dict(np.load(out/'panel.npz'))
    for k,h in cfg['panel'].items():
        assert sha256(np.ascontiguousarray(panel[k])).hexdigest()==h
    check_panel(panel,f257,f268,f278,f281)
    with np.load(out/'detail.npz') as archive,np.load(out/'Mean.npz') as mean:
        np.testing.assert_array_equal(archive['wire'],mean['wire'][:336])
        examples(out,panel,archive['decoded'],f257)
        hit = archive['decoded']==panel['ids'][0]
    available = hit.all(1)
    assert info['detail']==dict(token=hit.mean(),leaf=hit.reshape(-1,8).all(1).mean(),exact=available.mean(),
        marker=hit[QUERY,panel['pos']].mean(),bytes_per_record=1024)
    rates = {k:check_view(out,k,info,panel,available,f286,cfg['centers'],np.array(train['frequencies']))
             for k in info['views']}
    for k in ('Synopsis','Next',*COMPACT):
        for other,row in info['paired'][k].items():
            estimate(rates[k]-rates[other],row)
        views = info['views'][k]
        r = views['full']['intact']
        paired = info['paired'][k]
        ok = (rates[k].mean()>=.4 and r['ci95'][0]>.25 and min(r['directions']+r['orientations'])>.25
              and views['full']['pool']['p5']['estimate']>.25 and not views['spread']['collapsed']
              and views['full']['over_neutral']['ci95'][0]>0
              and all(paired[j]['ci95'][0]>0 for j in ('Shift','Mean','Trigram'))
              and (k not in COMPACT or paired[COMPACT[k]]['ci95'][0]>-.05))
        assert ok==info['passed'][k]==all(info['checks'][k].values())
    assert info['decision']==('success' if info['passed']['Synopsis'] else 'negative')
    print('F290 CPU recount passed',info['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==10
    audit(*map(Path,sys.argv[1:]))
