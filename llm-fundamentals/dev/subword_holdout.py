"""F268. Select balanced open episodes before a single gallery is scored."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import re
import sys

import numpy as np
import tokenizers
from tokenizers import Tokenizer

from audit257 import digest, load
from story_corpus import BASE, canonical

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00256-subword-holdout.json'
BANK = ('cat','dog','rabbit','horse','kitten','puppy','bunny','pony')
OFFSETS = (3,6)
SHARDS = ('data30.json','data31.json','data32.json')
SPACE = re.compile(rb' [A-Za-z]+')
ANIMAL = re.compile(r'\b(?:'+'|'.join(BANK)+r')\b')
UNSAFE = set('''toy toys stuffed doll dolls pretend pretending pretend imaginary imagination dream
dreams dreamed dreaming named called costume statue painting picture drawing pictures drew drawings
painted draw made carved plastic wooden paper clay like looked balloon mask puppet magic magical
robot ride rocking dress trick horsey show story book read clothes suit game card tag cake ice
hot candy chocolate toy soft plush top hat bed'''.split())
STOP = set('''a an about after again all also and any are as at away back be because before been
being both but by can could day did do does down each even every for from get go got had has have
he her here him his how i if in into is it its just little lots many me more much my no not of off
on once one only or other out over really said saw see she so some that the their them then there
they this time to too two up very was we went were what when where which while who will with
would you your'''.split())
FORMS = dict(was='be',were='be',went='go',got='get',saw='see',ate='eat',ran='run',gave='give',
             came='come',found='find',bought='buy',took='take',brought='bring',felt='feel',
             sat='sit',rode='ride',caught='catch',slept='sleep',knew='know',hid='hide',
             children='child',mice='mouse',feet='foot',teeth='tooth',met='meet',told='tell',
             thought='think',kittens='kitten',men='man',women='woman',flew='fly',grew='grow')


def stems(word):
    w = word.lower()
    if w in STOP:
        return set()
    forms = {w,FORMS.get(w,w)}
    for suffix in ('s','es','ed','ing','er','est','ly','ies','ied'):
        if w.endswith(suffix) and len(w)-len(suffix)>=2:
            v = w[:-len(suffix)]
            forms.update((v,v+'e'))
            if v[-1]==v[-2]:
                forms.add(v[:-1])
            if suffix.startswith('i'):
                forms.add(v+'y')
    return forms-STOP


def words(row):
    return row['text'].lower().split()


def context(row):
    return set().union(*(stems(w) for w in words(row) if w not in BANK))


def repeats(row):
    v = words(row)
    v[row['pos']] = '*'
    return {tuple(v[i:i+6]) for i in range(3)}


def safe(row):
    pos = row['pos']
    tokens = row['text'].split()
    if len(tokens)!=8 or pos not in OFFSETS or tokens[pos]!=row['marker']:
        return False
    other = [v.lower() for i,v in enumerate(tokens) if i!=pos]
    if set(other)&UNSAFE or not context(row):
        return False
    if any(v in BANK or v in ('cats','dogs','rabbits','horses','kittens','puppies',
                               'bunnies','ponies') for v in other):
        return False
    if tokens[pos-1].lower() in ('mr','mrs','miss','dear','sir','mrs'):
        return False
    return True


def write(path,data):
    with path.open('x') as f:
        json.dump(data,f,sort_keys=True,allow_nan=False)
        f.write('\n')


def inputs(f257,f235,f242,cache):
    a,b = digest(f235/'setup.json'),digest(f242/'setup.json')
    assert a=='3727a9dcb085cbc6818e6dc68aa095662561b1d33ee31c476b18485125a1834f'
    assert b=='bb7aef4655a9279bae32e92785ef0ce464cd635fa6d19395c11285c52cee50a9'
    one,two = load(f235/'setup.json'),load(f242/'setup.json')
    shards = one['selection']
    excluded = shards['excluded']
    assert sorted(excluded)==[f'data{i:02d}.json' for i in (*range(25),49)]
    assert set(SHARDS).isdisjoint(excluded)
    assert set(SHARDS).isdisjoint(two['selection']['opened'])
    assert digest(cache/"manifest.json")==load(f257/"setup.json")["manifest"]
    assert load(cache/"manifest.json")["shards"].items() <= excluded.items()
    corpus = load(f257/'verified.json')
    assert corpus==load(f257/'scores.json') and corpus['decision']=='success'
    assert corpus['setup']==digest(f257/'setup.json')
    assert digest(f257/'verified.json')=='3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b'
    for file,value in load(f257/'setup.json')['artifacts'].items():
        assert digest(f257/file)==value
    assert digest(f257/'train.bin')==corpus['splits']['train']['sha']
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    reserved = sorted({r['doc'] for obj in (one,two) for k in ('pilot','rows') for r in obj[k]})
    code = {m:digest(HERE/(m+'.py')) for m in ('audit257','story_corpus','subword_holdout',
                                            'audit268','test_subword_holdout')}
    return dict(f235=a,f242=b,f257=digest(f257/'verified.json'),code=code,spec_sha256=digest(SPEC),
                excluded=excluded,prior=reserved,shards={k:shards['shards'][k] for k in SHARDS},
                library=tokenizers.__version__,numpy=np.__version__)


def documents(job):
    name,sha = job
    raw = (BASE/name).read_bytes()
    assert sha256(raw).hexdigest()==sha
    return [canonical(r['story']) for r in json.loads(raw)]


def exclude(setup):
    seen = {bytes.fromhex(v) for v in setup['prior']}
    with ProcessPoolExecutor(max_workers=5, mp_context=mp.get_context("spawn")) as pool:
        for keys in pool.map(documents,sorted(setup['excluded'].items())):
            seen.update(keys)
    print('excluded',len(seen))
    return seen


def training_hits(f257,markers,wanted):
    table = np.zeros(10000,dtype=bool)
    table[list(markers)] = True
    packed = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    matches = set()
    for start in range(0,len(packed),1<<22):
        middle = np.flatnonzero(table[packed[start:start+(1<<22)]])+start
        for pos in OFFSETS:
            at = middle-pos
            at = at[(at>=0)&(at+8<=len(packed))]
            keys = packed[at[:,None]+np.arange(8)].view('V16').ravel()
            matches.update(wanted.intersection(x.tobytes() for x in keys))
    return matches


def key(row):
    return np.asarray(row['ids'],dtype='<u2').tobytes()


def proposals(text,enc,markers,pieces):
    ids = enc.ids
    offsets = None
    for i,token in enumerate(ids):
        if token not in markers:
            continue
        if offsets is None:
            offsets = enc.offsets
        for pos in OFFSETS:
            start = i-pos
            if start<0 or start+8>len(ids):
                continue
            candidate = ids[start:start+8]
            if not all(SPACE.fullmatch(pieces[j]) for j in candidate):
                continue
            lo,hi = offsets[start][0], offsets[start+7][1]
            if hi<len(text) and (text[hi].isalpha() or text[hi] in "'’-"):
                continue
            span = text[lo:hi]
            if b''.join(pieces[j] for j in candidate)!=span.encode():
                continue
            row = dict(ids=candidate,start=start,pos=pos,marker=markers[token],text=span,offset=lo)
            if safe(row):
                yield row


def eligible(f257,setup):
    excluded = exclude(setup)
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    markers = {pieces.index((' '+word).encode()):word for word in BANK}
    candidates = []
    for shard in SHARDS:
        raw = (BASE/shard).read_bytes()
        assert sha256(raw).hexdigest()==setup['shards'][shard]
        rows = json.loads(raw)
        for start in range(0,len(rows),384):
            good = []
            for i,r in enumerate(rows[start:start+384],start):
                text = r['story'].strip()
                if not ANIMAL.search(text):
                    continue
                doc = canonical(text)
                if doc in excluded:
                    continue
                excluded.add(doc)
                good.append((i,text,doc.hex()))
            for enc,(i,text,doc) in zip(tok.encode_batch([t for _,t,_ in good]),good,strict=True):
                for row in proposals(text,enc,markers,pieces):
                    rank = sha256(f"2681/{doc}/{row['start']}/{row['pos']}".encode()).hexdigest()
                    candidates.append(dict(**row,doc=doc,shard=shard,index=i,rank=rank))
        print(shard,'running candidate count',len(candidates))
    del excluded
    matches = training_hits(f257,markers,{key(r) for r in candidates})
    return [r for r in sorted(candidates,key=lambda r:r['rank']) if key(r) not in matches],len(matches)


def select(candidates):
    pools = {(m,p):[] for m in BANK for p in OFFSETS}
    for r in candidates:
        pools[r['marker'],r['pos']].append(r)
    counts = {f'{w}:{p+1}':len({r['doc'] for r in rows}) for (w,p),rows in pools.items()}
    docs,phrases = set(),set()
    groups = []
    for episode in range(66):
        need = [(m,OFFSETS[(int(i>=4)+episode)%2]) for i,m in enumerate(BANK)]
        chosen = {}
        used = [set(),set()]
        for j in sorted(range(8),key=lambda x:len(pools[need[x]])):
            for r in pools[need[j]]:
                if r['doc'] in docs or repeats(r)&phrases or context(r)&used[1-j//4]:
                    continue
                docs.add(r['doc'])
                phrases.update(repeats(r))
                used[j//4].update(context(r))
                chosen[j] = r
                break
            if j not in chosen:
                return groups,counts
        groups.append([chosen[i] for i in range(8)])
    return groups,counts


def build(f257,setup,link):
    rows,dropped = eligible(f257,setup)
    groups,counts = select(rows)
    common = {}
    for group in groups[2:]:
        for a in group[:4]:
            for b in group[4:]:
                for token in set(words(a))&set(words(b)):
                    common[token] = common.get(token,0)+1
    print(counts,len(groups),common)
    return dict(setup=link,decision='success' if len(groups)==66 else 'negative',
                pilot=groups[:2],report=groups[2:],support=counts,overlap=common,
                excluded_windows=dropped,eligible=len(rows))


def controls(f257):
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    for marker in BANK:
        part = ' '+marker
        assert tok.encode(part).ids==[pieces.index(part.encode())]
    a = dict(text=' One day the cat played in the garden',pos=3,marker='cat')
    b = dict(a,text=' One day the dog played in the garden',marker='dog')
    c = dict(text=' In town they play with a puppy outside',pos=6,marker='puppy')
    assert all(map(safe,(a,b,c)))
    assert repeats(a)&repeats(b) and repeats(a)&repeats(dict(a,text=' Every day the cat played in the garden'))
    assert context(a)&context(c) and not safe(dict(a,pos=6))
    assert not safe(dict(a,marker='rabbit'))
    assert [OFFSETS[i%2] for i in range(2)]==[3,6]
    assert [OFFSETS[(1+i)%2] for i in range(2)]==[6,3]
    groups = dict(manifests=3,markers=8,copies=2,overlap=2,orders=2,bytes=8)
    return [dict(group=k,metric='errors',count=n,value=0) for k,n in groups.items()]


def main(mode,out,f257,f235,f242,cache):
    out.mkdir(exist_ok=True,parents=True)
    setup = inputs(f257,f235,f242,cache)
    setup['observations'] = controls(f257)
    if mode=='preflight':
        return write(out/'setup.json',setup)
    assert setup==load(out/'setup.json')
    result = build(f257,setup,digest(out/'setup.json'))
    if mode=='run':
        write(out/'scores.json',result)
        with (out/'review.txt').open('x') as f:
            for group in result['pilot']+result['report']:
                f.write(' / '.join(r['text'].strip() for r in group)+'\n')
    else:
        assert mode=='verify' and result==load(out/'scores.json')
        write(out/'verified.json',result)
    print(result['decision'])


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
