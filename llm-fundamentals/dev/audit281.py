"""F281. Re-read all chosen rows and recount the diagnostic decisions on CPU."""
from collections import Counter
from hashlib import sha256
from math import sqrt
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from audit257 import digest,load
from story_corpus import BASE
from synopsis_gallery import HEROES

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00269-subword-matched.json'
BATCHES,RESERVED,SIZE = 1040,16,256
WIDTHS = dict(Synopsis=16,Next=16,Passage=64)


def bindings(out,f257,f278,cache):
    meta = load(out/'setup.json')
    score = load(out/'verified.json')
    assert score==load(out/'scores.json') and score['decision']=='success'
    assert score['setup']==digest(out/'setup.json') and score['raw']==digest(out/'pairs.npz')
    assert meta['spec_sha256']==digest(SPEC)
    plan = load(SPEC)
    assert plan['plan_sha256']==digest(SPEC.with_suffix('.md'))
    gates = plan['input']+plan['control']+plan['measurement']
    for goal,obs in zip(gates,meta['observations'],strict=True):
        assert (goal['group'],goal['metric'])==(obs['group'],obs['metric'])
        assert goal['limit']==obs['value']==0 and goal['min_count']<=obs['count']
    for module,h in meta['code'].items():
        assert digest(HERE/(module+'.py'))==h
    for key,folder in [('f257',f257),('f278',f278)]:
        assert digest(folder/'verified.json')==meta[key]
        record = load(folder/'verified.json')
        assert record['setup']==digest(folder/'setup.json') and record['decision']=='success'
    assert load(f278/'setup.json')['f257']==meta['f257']
    assert digest(f278/'inputs.npz')==load(f278/'verified.json')['raw']['inputs.npz']
    codec = load(f257/'setup.json')
    for name,want in codec['artifacts'].items():
        assert digest(f257/name)==want
    assert meta['manifest']==digest(cache/'manifest.json')==codec['manifest']
    manifest = load(cache/'manifest.json')
    assert manifest['code']==digest(HERE/'story_corpus.py')
    for split in ('validation','report','train'):
        assert digest(cache/(split+'.bin'))==manifest[split]['sha']
    for shard in (0,49,*range(2,22)):
        name = f'data{shard:02d}.json'
        assert digest(BASE/name)==manifest['shards'][name]
    return score,manifest


def windows(a):
    """Keep all bytes of every overlapping 16-ID word, including trailing zeros."""
    a = np.asarray(a,dtype='<u2')
    runs = np.lib.stride_tricks.sliding_window_view(a,16,axis=-1)
    return np.ascontiguousarray(runs).view('V32').reshape(-1).tolist()


def excluded(f278):
    counts = {'random':512,'random_pilot':4,'hard':128,'hard_pilot':4}
    ban = set()
    with np.load(f278/'inputs.npz',allow_pickle=False) as data:
        assert len(data.files)==8
        for split,rows in counts.items():
            for key,w in [('queries',16),('passages',64)]:
                a = data[split+'_'+key]
                assert a.shape==(rows,4,w) and a.dtype.kind in 'iu'
                assert a.min()>=0 and a.max()<10000
                ban.update(windows(a))
    assert ban and all(len(k)==32 for k in ban)
    return ban


def fields(path,ban):
    with np.load(path,allow_pickle=False) as archive:
        assert set(archive.files)==set(WIDTHS)|{'hero','row','shard'}
        result = {}
        for name in archive.files:
            a = archive[name]
            assert a.dtype.kind in 'iu' and a.min()>=0
            if name in WIDTHS:
                width = WIDTHS[name]
                assert a.shape==(BATCHES,SIZE,width) and a.max()<10000
                a = np.ascontiguousarray(a,dtype='<u2').reshape(-1,width)
                # Check each field across the entire train/diagnostic boundary.
                assert len(set(a.view('V'+str(width*2)).ravel().tolist()))==len(a)
            else:
                assert a.shape==(BATCHES,SIZE)
                if name=='hero':
                    assert a.max()<len(HEROES) and np.all(a==a[:,:1])
                if name=='shard':
                    assert a.min()>=2 and a.max()<=21
                a = a.ravel()
            result[name] = a
    n = len(result['hero'])
    assert n==266240 and (BATCHES-RESERVED)*SIZE==262144 and RESERVED*SIZE==4096
    a,b,p = result['Next'],result['Synopsis'],result['Passage']
    assert (a!=b).any(axis=1).all()
    assert ban.isdisjoint(windows(b))
    for start in range(0,n,2048):
        sl = slice(start,start+2048)
        # Include all windows that cross the passage/continuation boundary.
        assert ban.isdisjoint(windows(np.column_stack((p[sl],a[sl]))))
        inside = np.lib.stride_tricks.sliding_window_view(p[sl],16,axis=1)
        for view in (a[sl],b[sl]):
            assert not np.any(np.all(inside==view[:,None,:],axis=2))
    return result


def canonical(text):
    return sha256(' '.join(text.casefold().split()).encode()).digest()


def originals(manifest,data,f257):
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    seen = set()
    # Only the consumed prefixes of F146's two earlier splits are reserved.
    for shard,split in [(0,'validation'),(49,'report')]:
        quota = manifest[split]['used']
        before = len(seen)
        for record in load(BASE/f'data{shard:02d}.json'):
            story = record['story'].strip()
            if story:
                seen.add(canonical(story))
            if len(seen)-before==quota:
                break
        assert len(seen)-before==quota
    checked = 0
    for shard in range(2,int(data['shard'].max())+1):
        found = np.flatnonzero(data['shard']==shard)
        selected = {int(data['row'][i]):int(i) for i in found}
        assert len(selected)==len(found)
        rows = load(BASE/f'data{shard:02d}.json')
        assert not selected or max(selected)<len(rows)
        chosen = []
        for j,r in enumerate(rows):
            story = r['story'].strip()
            if story:
                key = canonical(story)
                if j in selected:
                    assert key not in seen
                    idx = selected[j]
                    summary = r['summary'].strip()
                    assert summary.startswith(HEROES[int(data['hero'][idx])]+' ')
                    chosen.append((idx,story,summary))
                seen.add(key)
        del rows
        assert len(chosen)==len(selected)
        for start in range(0,len(chosen),512):
            indices,stories,summaries = zip(*chosen[start:start+512])
            # Tokenize the complete stripped fields, then take only the registered IDs.
            body = [x.ids[32:112] for x in tok.encode_batch(list(stories))]
            synopsis = [x.ids[:16] for x in tok.encode_batch(list(summaries))]
            idx = list(indices)
            np.testing.assert_array_equal(body,np.column_stack((data['Passage'][idx],data['Next'][idx])))
            np.testing.assert_array_equal(synopsis,data['Synopsis'][idx])
        checked += len(chosen)
        print('F281 checked shard',shard,'total rows',checked,flush=True)
    assert checked==len(data['hero'])


def diagnostic(query,passages):
    """Sparse ID multisets. One vote for each of four queries in each direction."""
    def cosine(a,b):
        dot = sum(n*b[k] for k,n in a.items())
        return dot/sqrt(sum(x*x for x in a.values())*sum(x*x for x in b.values()))
    def votes(scores):
        best = max(scores)
        return [i for i,v in enumerate(scores) if best-v<=1e-9]
    assert len(query)==len(passages) and len(query)%4==0
    hits = [[],[]]
    for i in range(0,len(query),4):
        left = [Counter(x.tolist()) for x in query[i:i+4]]
        right = [Counter(x.tolist()) for x in passages[i:i+4]]
        matrix = [[cosine(u,v) for v in right] for u in left]
        for direction,rows in enumerate((matrix,zip(*matrix))):
            for j,row in enumerate(rows):
                top = votes(row)
                hits[direction].append(int(j in top)/len(top))
    assert all(len(x)==len(query) for x in hits)
    a,b = (sum(x)/len(x) for x in hits)
    return dict(forward=a,backward=b,estimate=(a+b)/2)


def audit(out,f257,f278,cache):
    score,manifest = bindings(out,f257,f278,cache)
    ban = excluded(f278)
    data = fields(out/'pairs.npz',ban)
    originals(manifest,data,f257)
    n = SIZE*RESERVED
    for name in ('Next','Synopsis'):
        actual = diagnostic(data[name][:n],data['Passage'][:n])
        for k,v in actual.items():
            assert abs(v-score['lexical'][name][k])<1e-12,(name,k,v,score['lexical'][name][k])
        print(name,actual)
    print('F281 independent CPU checks passed',len(ban),'excluded 16-ID strings')


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    audit(*map(Path,sys.argv[1:]))
