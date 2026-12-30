"""F275. Independently read the original records, exclusions, lexical ties and preview."""
from hashlib import sha256
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer
from audit257 import digest,load
from story_corpus import BASE
from synopsis_gallery import GENERIC,HEROES,SPLITS,STARTERS,content

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00263-subword-synopsis.json'


def bindings(out,f257,f235,f242,f268,cache):
    record,setup = load(out/'verified.json'),load(out/'setup.json')
    assert record==load(out/'scores.json') and record['setup']==digest(out/'setup.json')
    assert setup['spec_sha256']==digest(SPEC)
    plan = load(SPEC)
    assert plan['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for rule,o in zip(plan['input']+plan['control']+plan['measurement'],setup['observations'],strict=True):
        assert (rule['metric'],rule['group'])==(o['metric'],o['group'])
        assert rule['limit']==o['value']==0 and rule['min_count']<=o['count']
    for key,want in setup['code'].items():
        assert digest(HERE/(key+'.py'))==want
    for name,want in record['raw'].items():
        assert digest(out/name)==want
    assert digest(f257/'verified.json')==setup['f257']
    assert digest(f235/'setup.json')==setup['f235']
    assert digest(f242/'setup.json')==setup['f242']
    assert digest(f268/'verified.json')==setup['f268']
    assert digest(cache/'manifest.json')==load(f257/'setup.json')['manifest']
    manifest = load(cache/'manifest.json')
    assert manifest['shards'].items() <= setup['excluded'].items()
    for split in ('train','report','validation'):
        assert digest(cache/(split+'.bin'))==manifest[split]['sha']
        assert digest(f257/(split+'.bin'))==load(f257/'verified.json')['splits'][split]['sha']
    assert sorted(setup['excluded'])==[f'data{i:02d}.json' for i in (*range(25),49)]
    assert sorted(setup['shards'])==[f'data{i}.json' for i in (30,31,32)]
    blocked = {row['doc'] for d in (f235,f242) for k in ('pilot','rows') for row in load(d/'setup.json')[k]}
    old = load(f268/'verified.json')
    blocked.update(r['doc'] for group in old['pilot']+old['report'] for r in group)
    assert set(setup['prior'])==blocked
    counts = {k:len(record['records'][k]) for k in SPLITS}
    assert counts==record['counts'] and counts['hard']<=128
    ok = counts['random']==512 and counts['hard']>=64 and counts['random_pilot']==counts['hard_pilot']==4
    assert record['decision']==('success' if ok else 'negative')
    return record,setup


def clean(train,expected,chunk=1<<20):
    """Use two independent screens at disjoint positions. Confirm hits with full bytes."""
    target = np.frombuffer(b''.join(expected),dtype='<u2').reshape(-1,16)
    def probe(x,j):
        return ((x[:,j].astype('i8')*9973+x[:,j+5])*9973+x[:,j+10])%(1<<24)
    filters = np.zeros((2,1<<24),dtype=bool)
    for side in (0,1):
        filters[side,probe(target,side*4)] = True
    for i in range(0,len(train)-15,chunk):
        block = np.lib.stride_tricks.sliding_window_view(train[i:i+chunk+15],16)
        test = block[filters[0,probe(block,0)]]
        test = test[filters[1,probe(test,4)]]
        assert expected.isdisjoint(map(bytes,test))


def recount(matrix,truth,rival,output):
    """Check the stem baseline for each episode by enumerating individual decisions."""
    for field in ('four','two'):
        if field not in output:
            continue
        hits,ties = [],0
        for i,m in enumerate(matrix):
            scores = []
            for reverse in (False,True):
                for j in range(4):
                    a = np.argsort(truth[i])[j] if reverse else truth[i,j]
                    vals = m[:,j] if reverse else m[j]
                    if field=='two':
                        b = np.argsort(rival[i])[j] if reverse else rival[i,j]
                        vals,a = vals[[a,b]],0
                    winners = vals==vals.max()
                    scores.append(int(winners[a])/winners.sum())
                    ties += int(winners.sum()>1)
            hits.append(scores)
        x = np.asarray(hits)
        actual = output[field]
        assert actual['ties']==ties and actual['strict']==int((x==1).sum())
        np.testing.assert_allclose(actual['episodes'],x.mean(1),atol=1e-12,rtol=0)
        assert abs(actual['estimate']-x.mean())<1e-12
        draws = np.random.default_rng(2751).choice(len(x),size=(5000,len(x)))
        ci = np.percentile(x.mean(1)[draws].mean(1),[2.5,97.5])
        np.testing.assert_allclose(actual['ci95'],ci,atol=1e-12,rtol=0)


def audit(out,f257,f235,f242,f268,cache):
    record,setup = bindings(out,f257,f235,f242,f268,cache)
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    with np.load(out/'inputs.npz') as a, np.load(out/'labels.npz') as b:
        fields,labels = dict(a),dict(b)
    assert set(fields)=={k+'_'+v for k in SPLITS for v in ('queries','passages')}
    assert set(labels)=={k+'_'+v for k in SPLITS for v in ('truth','rival','exact')}
    docs,visible,grams = {},set(),set()
    def blocks(name):
        text = (out/name).read_text()
        return text.removesuffix('\n\n').split('\n\n') if text else []
    preview,sample = blocks('review.txt'),blocks('sample.txt')
    answers = (out/'answers.tsv').read_text().splitlines()[1:]
    for split in SPLITS:
        rows = record['records'][split]
        n = len(rows)
        q,p = fields[split+'_queries'],fields[split+'_passages']
        t,r,w = (labels[split+'_'+key] for key in ('truth','rival','exact'))
        assert q.dtype==p.dtype==np.int64 and q.shape==(n,4,16) and p.shape==(n,4,64)
        assert t.shape==r.shape==w.shape==(n,4) and w.dtype==np.bool_
        assert np.all(np.sort(t,axis=1)==np.arange(4))
        hard = split.startswith('hard')
        if hard:
            assert np.all(np.sort(r,axis=1)==np.arange(4)) and (t!=r).all()
        else:
            assert (r==-1).all() and not w.any()
        matrix = np.zeros((n,4,4),dtype=int)
        for i,group in enumerate(rows):
            hero = group['hero']
            assert hero in HEROES and len(group['rows'])==4
            x,y = [[b''.join(pieces[k] for k in row).decode() for row in side] for side in (q[i],p[i])]
            block = preview.pop(0)
            lines = block.splitlines()
            assert lines[0]==f'{split} {i+1}' and len(lines)==9
            if i<12 and not split.endswith('_pilot'):
                assert block==sample.pop(0)
            k,num,true,other,exact = answers.pop(0).split('\t')
            assert k==split and int(num)==i+1
            assert list(map(int,exact))==w[i].astype('i8').tolist()
            for j,line in enumerate(x+y):
                assert lines[j+1][4:]==line.replace('\n','\\n').replace('\r','\\r')
                tokens = tuple(re.findall('[a-z]+',line.lower()))
                assert tokens not in visible
                visible.add(tokens)
                assert set(re.findall(r'\b[A-Z][A-Za-z]*\b',line))-STARTERS=={hero}
                actual = q[i,j] if j<4 else p[i,j-4]
                grams.update(np.asarray(actual[z:z+16],dtype='<u2').tobytes() for z in range(len(actual)-15))
            left,right = [[content(s,hero) for s in side] for side in (x,y)]
            for j,row in enumerate(group['rows']):
                a,b = t[i,j],r[i,j]
                assert true[j]=='ABCD'[a] and other[j]=='ABCD-'[b]
                assert row['doc'] not in docs and row['shard'] in setup['shards']
                docs[row['doc']] = (group,row,q[i,j],p[i,a],x[j],y[a])
                terms = lambda s: ' '+' '.join(re.findall('[a-z]+',s.casefold()))+' '
                assert terms(x[j]) not in terms(y[a])
                roots = left[j][1]&right[a][1]
                assert sorted(roots)==row['shared'] and len(roots)>=2 and roots-GENERIC
                matrix[i,j] = [len(left[j][1]&h[1]) for h in right]
                if hard:
                    z = int(np.where(t[i]==b)[0][0])
                    assert r[i,z]==a
                    def overlaps(axis):
                        return {left[u][axis]&right[v][axis] for u in (j,z) for v in (a,b)}
                    assert overlaps(1)=={roots} and w[i,j]==(len(overlaps(0))==1)
                    assert set(np.where(matrix[i,j]>=len(roots))[0])=={a,b}
        if n:
            recount(matrix,t,r,record['lexical'][split]['stem_count'])
    assert not preview and not sample and not answers
    assert len(docs)==4*sum(record['counts'].values()) and docs.keys().isdisjoint(setup['prior'])
    def key(text):
        return sha256(' '.join(text.casefold().split()).encode()).hexdigest()
    remaining = set(docs)
    for shard,want in setup['shards'].items():
        assert digest(BASE/shard)==want
        stories = load(BASE/shard)
        for doc,(group,row,q,p,x,y) in docs.items():
            if row['shard']!=shard:
                continue
            source = stories[row['index']]
            assert source['source']==group['source'] and key(source['story'])==doc
            assert source['summary'].strip().startswith(group['hero']+' ')
            for field,ids,text,start in [('summary',q,x,0),('story',p,y,32)]:
                original = source[field].strip()
                encoded = tok.encode(original)
                if field=='story':
                    assert len(encoded.ids)==row['length'] and len(encoded.ids)//128==group['band']
                assert encoded.ids[start:start+len(ids)]==ids.tolist()
                lo,hi = encoded.offsets[start][0],encoded.offsets[start+len(ids)-1][1]
                assert original[lo:hi]==text
            remaining.remove(doc)
        del stories
    assert not remaining
    for name,want in setup['excluded'].items():
        assert digest(BASE/name)==want
        assert docs.keys().isdisjoint(key(row['story']) for row in load(BASE/name))
    clean(np.memmap(f257/'train.bin',mode='r',dtype='<u2'),grams)
    print('F275 independent recount passed',len(docs),'stories and',len(grams),'distinct 16-ID runs')


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    audit(*map(Path,sys.argv[1:]))
