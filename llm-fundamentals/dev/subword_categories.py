"""F309. Select eight-way cross-word galleries without loading a model."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import re
import sys

import numpy as np
import tokenizers
from tokenizers import Tokenizer

from audit257 import digest, load
from story_corpus import BASE, canonical
import subword_holdout as holdout

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00297-subword-categories.json'
MODULES = ('story_corpus','audit257','subword_holdout','subword_categories',
           'test_subword_categories','audit309')
PRIOR = {
    257:'3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b',
    268:'784863def2605595acfcc7643540f2cead8935b3f37f6eeb5cbc21ca520493d1',
    278:'01501d0615df982250854f3f46538e6b8c62e32e100b3071e8fc98bbc163421d',
    281:'e0409a96922a7f3901469ff22606c53c86776405744d5d602703b42876cd9316',
}
SEED = 3091
SHARDS = tuple(f'data{i}.json' for i in range(30,33))
POS = (4,11)
SHAPE = (48,2,8)
LABELS = ('Vehicles','Clothing','Instruments','Furniture','Prepared food','Weather','Family','Tableware')
GROUPS = (('car','truck','train','boat'), ('hat','coat','dress','shirt'),
          ('piano','guitar','violin','drum'), ('chair','table','bed','couch'),
          ('bread','cake','sandwich','pizza'), ('rain','snow','wind','storm'),
          ('brother','sister','mommy','grandma'), ('spoon','bowl','fork','knife'))
WORDS = tuple(w for group in GROUPS for w in group)
PLURALS = dict(dress='dresses',mommy='mommies',knife='knives',sandwich='sandwiches',couch='couches')
ALL_FORMS = set(WORDS) | {PLURALS.get(w,w+'s') for w in WORDS}
PREFIX = set('''a an the his her my our their your its this that some any one blue red green pink
yellow new old favorite big small tiny little wooden pretty beautiful funny lovely nice warm soft
shiny yummy delicious heavy strong loud quiet bright special brown white black fast long hot cold'''.split())
POSSIBLE = re.compile(r' (?:'+'|'.join(WORDS)+r')\b')
LETTERS = re.compile('[A-Za-z]+')
JOIN = "'’-"


def inputs(f257,f268,f278,f281):
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    code = {k:digest(HERE/(k+'.py')) for k in MODULES}
    meta, prior = {}, {}
    for n,path in zip(PRIOR,(f257,f268,f278,f281),strict=True):
        assert digest(path/'verified.json') == PRIOR[n]
        s = prior[n] = load(path/'verified.json')
        assert s == load(path/'scores.json') and s['decision'] == 'success'
        assert s['setup'] == digest(path/'setup.json')
        obj = meta[n] = load(path/'setup.json')
        for k,h in PRIOR.items():
            if 'f'+str(k) in obj:
                assert obj['f'+str(k)] == h
    assert meta[268]['code']['subword_holdout'] == code['subword_holdout']
    assert meta[268]['code']['story_corpus'] == code['story_corpus']
    assert meta[257]['library'] == digest(Path(tokenizers.tokenizers.__file__))
    for name,h in meta[257]['artifacts'].items():
        assert digest(f257/name) == h
    assert digest(f257/'train.bin') == prior[257]['splits']['train']['sha']
    assert digest(f281/'pairs.npz') == prior[281]['raw']
    shards = meta[268]['shards']
    excluded = meta[268]['excluded']
    assert set(shards) == set(SHARDS) and shards.items() <= meta[278]['shards'].items()
    assert excluded == meta[278]['excluded']
    assert set(excluded) == {f'data{i:02d}.json' for i in (*range(25),49)}
    for name,h in {**shards,**excluded}.items():
        assert digest(BASE/name) == h
    reserved = set(meta[268]['prior'])
    animals = {r['doc'] for k in ('pilot','report') for g in prior[268][k] for r in g}
    summaries = {r['doc'] for groups in prior[278]['records'].values()
                 for g in groups for r in g['rows']}
    assert len(animals) == 528 and sorted(reserved|animals) == meta[278]['prior']
    assert len(summaries) == 4*sum(prior[278]['counts'].values())
    assert summaries.isdisjoint(reserved|animals) and animals.isdisjoint(reserved)
    return dict(spec_sha256=digest(SPEC),code=code,seed=SEED,shards=shards,excluded=excluded,
                prior=sorted(reserved|animals|summaries),numpy=np.__version__,tokenizers=tokenizers.__version__,
                library=meta[257]['library'],**{'f'+str(k):h for k,h in PRIOR.items()})


def vocabulary(tok,pieces):
    assert len(pieces) == len(set(pieces)) == 10000
    ids = []
    for w in WORDS+('thing',):
        raw = ' '+w
        key = pieces.index(raw.encode())
        assert tok.encode(raw).ids == [key] and tok.decode([key]) == raw
        ids.append(key)
    assert len(set(ids)) == 33
    return np.array(ids[:-1],dtype='<i8').reshape(8,4), ids[-1]


def schedule():
    """Alternate which side has the early marker, shuffle pairs per class and orientation."""
    rng = np.random.default_rng(SEED)
    base = list(permutations(range(4),2))*2
    words = np.empty(SHAPE,dtype='<i8')
    for c in range(8):
        for parity in (0,1):
            words[parity::2,:,c] = rng.permutation(base)
    pos = np.array(POS,dtype='<i8')[np.indices(SHAPE)[:2].sum(0)%2]
    check_schedule(words,pos)
    return words,pos


def check_schedule(words,pos):
    assert words.shape == pos.shape == SHAPE
    assert (pos[...,0,None] == pos).all()
    assert (pos[::2,0] == 4).all() and (pos[1::2,0] == 11).all() and (pos.sum(1) == 15).all()
    for c in range(8):
        for parity in (0,1):
            assert Counter(map(tuple,words[parity::2,:,c])) == Counter(list(permutations(range(4),2))*2)


def boundary(text,k):
    """Keep both halves of a contraction, identifier or hyphenated word together."""
    if k == 0 or k == len(text):
        return True
    a,b = text[k-1],text[k]
    left,right = a.isalnum() or a=='_',b.isalnum() or b=='_'
    return not (left and (right or b in JOIN) or right and a in JOIN)


@lru_cache(maxsize=32768)
def roots(word):
    return frozenset(holdout.stems(word))


def context(window):
    words = set(LETTERS.findall(window.lower())) - ALL_FORMS
    return frozenset().union(*(roots(w) for w in words))


def allowed(text,lo,hi,at,word):
    """at points to the one space included in the marker ID in the source."""
    end = at+1+len(word)
    if not (0 <= lo < at < end <= hi <= len(text)) or text[at:end] != ' '+word:
        return False
    if not (boundary(text,lo) and boundary(text,hi) and boundary(text,end)):
        return False
    window = text[lo:hi]
    if not window.isascii():
        return False
    preceding = re.search(r'\b([A-Za-z]+)\Z',text[lo:at])
    if not preceding or preceding[1].lower() not in PREFIX:
        return False
    if [v for v in LETTERS.findall(window.lower()) if v in ALL_FORMS] != [word]:
        return False
    return bool(context(window))


@dataclass(frozen=True,slots=True)
class Row:
    word: str
    pos: int
    ids: tuple
    text: str
    doc: str
    shard: int
    row: int
    start: int
    offset: int

    def rank(self):
        h = sha256(f'{SEED}/{self.doc}/{self.start}/{self.pos}'.encode()).digest()
        return h,self.shard,self.row,self.start

    def masked(self,neutral):
        return self.ids[:self.pos]+(neutral,)+self.ids[self.pos+1:]


def windows(text,enc,markers,pieces,tok,doc,shard,index):
    ids = enc.ids
    offsets = None
    for i,token in enumerate(ids):
        if token not in markers:
            continue
        word = markers[token]
        if offsets is None:
            offsets = enc.offsets
        a,b = offsets[i]
        if text[a:b] != ' '+word:
            continue
        for pos in POS:
            start = i-pos
            if start < 0 or start+16 > len(ids):
                continue
            lo,hi = offsets[start][0],offsets[start+15][1]
            if not allowed(text,lo,hi,a,word):
                continue
            seq = ids[start:start+16]
            raw = text[lo:hi]
            if b''.join(pieces[j] for j in seq) != raw.encode():
                continue
            if tok.encode(raw).ids != seq:
                continue
            yield Row(word,pos,tuple(seq),raw,doc,shard,index,start,lo)


def eligible(setup,tok,pieces,markers):
    # F268 rebuilds the canonical exclusion set from all 26 excluded source files.
    banned = holdout.exclude(setup)
    ids = dict(zip(markers.ravel().tolist(),WORDS,strict=True))
    pools = {(w,p):[] for w in WORDS for p in POS}
    for shard,name in enumerate(SHARDS,30):
        raw = (BASE/name).read_bytes()
        assert sha256(raw).hexdigest() == setup['shards'][name]
        stories = json.loads(raw)
        del raw
        for start in range(0,len(stories),512):
            todo = []
            for i,entry in enumerate(stories[start:start+512],start):
                text = entry['story'].strip()
                if not POSSIBLE.search(text):
                    continue
                doc = canonical(text)
                if doc in banned:
                    continue
                banned.add(doc)
                todo.append((text,doc.hex(),i))
            if not todo:
                continue
            for enc,(text,doc,index) in zip(tok.encode_batch([e[0] for e in todo]),todo,strict=True):
                for r in windows(text,enc,ids,pieces,tok,doc,shard,index):
                    pools[r.word,r.pos].append(r)
        del stories
        print(name,'running candidate count',sum(map(len,pools.values())),flush=True)
    return pools


def select(pools,words,pos,neutral):
    """Least document support first. Backtrack in fixed hash order if an earlier pick blocks a slot."""
    check_schedule(words,pos)
    support = {}
    for (w,p),pool in pools.items():
        pool.sort(key=Row.rank)
        support[w,p] = len({r.doc for r in pool})
    detail = {w:{str(p):support[w,p] for p in POS} for w in WORDS}
    print('Distinct eligible documents by word and position',detail,flush=True)
    for w in WORDS:
        if min(support[w,p] for p in POS)<12 or len({r.doc for p in POS for r in pools[w,p]})<24:
            raise ValueError(f'Insufficient distinct documents for {w}')
    needs = {k:(GROUPS[k[2]][words[k]],int(pos[k])) for k in np.ndindex(SHAPE)}
    order = sorted(needs,key=lambda k:support[needs[k]])
    result = np.empty(SHAPE,dtype=object)
    # Each lock records an earlier assignment that would have to change.
    # On a dead end skip unrelated choices instead of enumerating their permutations.
    docs,masked = {},{}
    bags = [[{},{}] for _ in range(48)]
    backtracks = 0

    def assign(i):
        nonlocal backtracks
        if i == len(order):
            return None
        slot = order[i]
        e,side,_ = slot
        opposite = bags[e][1-side]
        conflicts = set()
        for candidate in pools[needs[slot]]:
            if candidate.doc in docs:
                conflicts.add(docs[candidate.doc])
                continue
            key = candidate.masked(neutral)
            if key in masked:
                conflicts.add(masked[key])
                continue
            ctx = context(candidate.text)
            if not ctx.isdisjoint(opposite):
                conflicts.update(opposite[w] for w in ctx if w in opposite)
                continue
            old = bags[e][side]
            bags[e][side] = dict.fromkeys(ctx,i) | old
            docs[candidate.doc] = masked[key] = i
            result[slot] = candidate
            blocked = assign(i+1)
            if blocked is None:
                return None
            backtracks += 1
            bags[e][side] = old
            del docs[candidate.doc],masked[key]
            if i not in blocked:
                return blocked
            conflicts.update(blocked-{i})
        return conflicts

    if assign(0) is not None:
        raise ValueError('No feasible 48-gallery assignment')
    assert len(docs) == len(masked) == 768 and all(a.keys().isdisjoint(b) for a,b in bags)
    return result,dict(documents=detail,candidates=sum(map(len,pools.values())),backtracks=backtracks)


def pack(rows,words,pos,markers,neutral,tok,pieces):
    fields = dict(markers=markers,neutral=np.array(neutral,dtype='<i8'),word=words,pos=pos)
    for k in ('shard','row','start','offset','text','doc'):
        dtype = str if k in ('doc','text') else '<i8'
        fields[k] = np.array([getattr(r,k) for r in rows.flat],dtype=dtype).reshape(SHAPE)
    ids = fields['ids'] = np.asarray([r.ids for r in rows.flat],dtype='<u2').reshape(SHAPE+(16,))
    true = markers[np.arange(8),words]
    assert np.array_equal(np.take_along_axis(ids,pos[...,None],-1)[...,0],true)
    changed = ids.copy()
    np.put_along_axis(changed,pos[...,None],neutral,axis=-1)
    for block in (ids,changed):
        texts = [b''.join(pieces[j] for j in seq).decode('ascii') for seq in block.reshape(-1,16)]
        assert len(set(texts)) == len(set(map(bytes,block.reshape(-1,16)))) == 768
        if block is ids:
            assert texts == fields['text'].ravel().tolist()
        assert all(a.ids == list(b) for a,b in zip(tok.encode_batch(texts),block.reshape(-1,16),strict=True))
    return fields


def review(fields):
    lines = ['F309 · Open TinyStories windows · token positions start at zero']
    for e in range(48):
        lines.append(f'\nGallery {e+1:02d}')
        for side,label in enumerate(('A','B')):
            for c,group in enumerate(LABELS):
                k = (e,side,c)
                marker = GROUPS[c][fields['word'][k]]
                text = json.dumps(str(fields['text'][k]),ensure_ascii=True)
                lines.append(f'{label}  {group:<14}  {marker:<9}  @{fields["pos"][k]:2d}  {text}')
    return '\n'.join(lines)+'\n'


def scan(seq,markers,wanted,chunk=1<<20):
    """Inspect every legal start. Reject by marker ID first, compare all 32 bytes second."""
    assert seq.dtype == np.dtype('<u2') and seq.ndim in (1,2)
    mask = np.zeros(10000,dtype=bool)
    mask[np.asarray(markers).reshape(-1)] = True
    hits = set()
    count = 0

    def block(x):
        nonlocal count
        if x.shape[-1]<16:
            return
        views = np.lib.stride_tricks.sliding_window_view(x,16,axis=-1)
        selected = views[mask[views[...,4]]|mask[views[...,11]]]
        count += views.size//16
        keys = np.ascontiguousarray(selected).view('V32').ravel().tolist()
        hits.update(wanted[key] for key in keys if key in wanted)

    if seq.ndim == 1:
        for i in range(0,len(seq)-15,chunk):
            block(seq[i:i+chunk+15])
    else:
        rows = max(1,chunk//seq.shape[1])
        for i in range(0,len(seq),rows):
            block(seq[i:i+rows])
    return dict(starts=count,hits=sorted(hits))


def check_training(fields,f257,f281):
    wanted = {bytes(row):i for i,row in enumerate(fields['ids'].reshape(-1,16))}
    assert len(wanted) == 768
    markers = fields['markers']
    train = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    results = {'F257':scan(train,markers,wanted)}
    with np.load(f281/'pairs.npz',allow_pickle=False) as f:
        data = {}
        for field,length in [('Passage',64),('Next',16),('Synopsis',16)]:
            seq = f[field]
            assert seq.shape == (1040,256,length)
            data[field] = seq.reshape(-1,length)
            results[field] = scan(data[field],markers,wanted)
        # These fifteen extra starts span the passage/continuation cut. Never join distinct rows.
        seam = np.concatenate([data['Passage'][:,-15:],data['Next'][:,:15]],axis=1)
        results['Boundary'] = scan(seam,markers,wanted)
    return results


def controls():
    def valid(text,word='car'):
        return allowed(text,0,len(text),text.index(' '+word),word)
    assert valid(' Lily found a red car near home.')
    assert not valid(' Lily found a red carpet near home.')
    assert not valid(' Lily found a red car and a truck.')
    assert not valid(' Lily found a red car and knives.')
    assert not valid(' Lily found a red car and sandwiches.')
    assert not valid(' Lily liked car stories.')
    assert not valid(' Lily found a red car-shaped toy.')
    assert not valid(' it was a car and it was his')
    assert not boundary("winter's",6) and not boundary('winter',2)
    assert canonical('The CAR') == canonical(' the   car ')
    assert context(' they were riding a boat') & context(' he rode a train')
    assert context(' Lilies bloom by the car').isdisjoint(context(' Rain in the city'))
    x = np.arange(91,dtype='<u2')
    wanted = {bytes(x[25:41]):0,bytes(x[63:79]):1}
    assert scan(x,[29,74],wanted,chunk=7) == dict(starts=76,hits=[0,1])
    assert scan(x[:80].reshape(2,40),[29,74],wanted,chunk=7) == dict(starts=50,hits=[1])
    cut = np.concatenate([x[49:64],x[64:79]])[None]
    assert scan(cut,[74],wanted) == dict(starts=15,hits=[1])
    a,b = schedule()
    c,d = schedule()
    assert np.array_equal(a,c) and np.array_equal(b,d)
    return dict(boundary=9,overlap=6,orders=len(a))


def observations(markers):
    counts = dict(archives=len(PRIOR),vocab=markers.size+1,bytes=markers.size,**controls())
    spec = load(SPEC)
    checks = []
    for field in ('input','control','measurement'):
        for item in spec[field]:
            key = item['group']
            assert item['metric'] == 'errors' and item['limit'] == 0 and item['op'] == '=='
            assert counts[key] >= item['min_count']
            checks.append(dict(group=key,metric='errors',value=0,count=counts[key]))
    return checks


def main(mode,out,f257,f268,f278,f281):
    assert mode in ('preflight','run','verify')
    out.mkdir(parents=True,exist_ok=True)
    setup = inputs(f257,f268,f278,f281)
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    pieces = [bytes.fromhex(v) for v in load(f257/'pieces.json')]
    markers,neutral = vocabulary(tok,pieces)
    setup.update(markers=markers.tolist(),neutral=neutral,observations=observations(markers))
    if mode == 'preflight':
        return holdout.write(out/'setup.json',setup)
    assert setup == load(out/'setup.json')
    words,pos = schedule()
    rows,support = select(eligible(setup,tok,pieces,markers),words,pos,neutral)
    fields = pack(rows,words,pos,markers,neutral,tok,pieces)
    path,preview = out/'panel.npz',out/'review.txt'
    if mode == 'run':
        with path.open('xb') as f:
            np.savez(f,**fields)
        with preview.open('xb') as f:
            f.write(review(fields).encode('utf-8'))
    else:
        with np.load(path,allow_pickle=False) as f:
            assert set(fields) == set(f.files)
            for k,x in fields.items():
                np.testing.assert_array_equal(x,f[k],strict=True)
        assert preview.read_bytes() == review(fields).encode('utf-8')
    train = check_training(fields,f257,f281)
    decision = 'negative' if any(v['hits'] for v in train.values()) else 'success'
    result = dict(setup=digest(out/'setup.json'),raw=digest(path),review=digest(preview),
                  support=support,training=train,galleries=48,documents=768,masked=768,
                  decision=decision)
    print(result,flush=True)
    if mode == 'run':
        holdout.write(out/'scores.json',result)
    else:
        assert result == load(out/'scores.json')
        holdout.write(out/'verified.json',result)


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 7
    main(sys.argv[1],*map(Path,sys.argv[2:]))
