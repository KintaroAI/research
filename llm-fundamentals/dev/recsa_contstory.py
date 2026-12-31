"""F543. Unannounced natural text, one triplet per story and a continuous block of targets."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

from story_corpus import BASE,canonical
from subword_recheck import corpus_matches
from audit257 import digest,load
from recsa_wordpanel import endings
from recsa_wordbank import HERE,path

PILOT,REPORT = 128,2048
SHARDS = (46,47,48)
N,COUNT,BANK = 16384,128,15744
Q = np.arange(N-COUNT,N)
GROUPS = ('Interrupted','Removed','Intact')
DURATIONS = (3072,7168,11264,15360)
F534 = 'exp_00534/001_words'
F541 = 'exp_00541/001_floor'
EQ = np.testing.assert_array_equal


def shard_info(root):
    original = root/'exp_00235/001_deep/setup.json'
    assert digest(original)=='3727a9dcb085cbc6818e6dc68aa095662561b1d33ee31c476b18485125a1834f'
    selection = load(original)['selection']
    refs = dict(selection['shards'],**selection['excluded'])
    return {f'data{i}.json':refs[f'data{i}.json'] for i in SHARDS}


def offsets(i):
    j = (PILOT+REPORT)//2
    return 276_000_000+i*(N+1) if i<j else 351_000_000+(i-j)*(N+1)


def trailing(x,ends):
    if not 225<=len(x)<=512:
        return
    possible = np.flatnonzero(ends[x[63:len(x)-160]])
    if len(possible):
        return int(possible[-1]+64)


def shard(job):
    f257,n,sha = job
    p = BASE/f'data{n}.json'
    assert digest(p)==sha
    docs = load(p)
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    end = endings(f257)
    rows = []
    for j in np.random.default_rng(5431+n).permutation(len(docs)):
        t = docs[j]['story'].strip()
        x = np.asarray(tok.encode(t,add_special_tokens=False).ids,dtype='<u2')
        cut = trailing(x,end)
        if cut is None:
            continue
        rows.append((dict(shard=n,index=int(j),doc=canonical(t).hex(),cut=cut,length=len(x)),x))
        if len(rows)==900:
            break
    assert len(rows)==900
    return rows


def select(parts,previous,text,frequencies):
    pairs = [pair for triplet in zip(*parts,strict=True) for pair in triplet]
    old = set(row['doc'] for row in previous)
    suffixes = np.stack([x[-COUNT:] for _,x in pairs])
    matches = corpus_matches(text,{'t':suffixes},frequencies)['t']
    panel = []
    used = set()
    totals = []
    for index,n in enumerate(SHARDS):
        ok = []
        for i in range(index,len(pairs),3):
            row,x = pairs[i]
            assert row['shard']==n
            y = x[-COUNT:].tobytes()
            if matches[i] or row['doc'] in old or y in used:
                continue
            old.add(row['doc'])
            used.add(y)
            ok.append((row,x))
        totals.append(len(ok))
        panel.append(ok)
    selected = [panel[i%3][i//3] for i in range(PILOT+REPORT)]
    return selected,dict(eligible=totals,matches=int(matches.sum()))


def compose(selected,text):
    rng = np.random.default_rng(5431)
    lengths = np.array([rng.permutation(DURATIONS) for _ in range(len(selected)//4)]).ravel()
    rows,streams = [],{g:[] for g in GROUPS}
    centers = []
    for i,((r,x),width) in enumerate(zip(selected,lengths,strict=True)):
        start = offsets(i)
        cut = r['cut']
        f = text[start:start+N+1].copy()
        last = N+1-len(x)
        original = f.copy()
        original[last-1] = 2311
        original[last:] = x
        removed = f.copy()
        removed[last+cut:] = x[cut:]
        split = removed.copy()
        first = int(last-width)
        assert first>24 and first+cut<BANK
        split[first-1] = 2311
        split[first:first+cut] = x[:cut]
        streams['Intact'].append(original)
        streams['Removed'].append(removed)
        streams['Interrupted'].append(split)
        rows.append(dict(r,width=int(width),start=start,first=first))
        centers.append([first,first+cut])
    panel = {k:np.stack(records) for k,records in streams.items()}
    panel['source'] = np.array(centers)
    return rows,panel


def labels(panel,lex):
    """Evaluation only. Annotate whole-word repetitions and any matching group."""
    x = panel['Interrupted']
    y = x[:,-COUNT:]
    whole = lex['target'][y]&np.c_[lex['complete'][y[:,1:]],np.ones(len(y),bool)]
    match = np.full(y.shape,-1,dtype=np.int32)
    for i,(l,r) in enumerate(panel['source']):
        cand = np.arange(l,r-24)
        good = lex['target'][x[i,cand]]&lex['complete'][x[i,cand+1]]
        for pos in cand[good]:
            match[i,whole[i]&(y[i]==x[i,pos])] = pos
    return dict(target=y.copy(),cue=match,held=lex['held'][y]&(match>=0))


def spec(root):
    f257 = path(root,257)
    previous = root/F534
    assert load(previous/'setup.json')['source']==digest(previous/'source.json')
    for file in ('train.npz','lex.npz','rows.json'):
        assert digest(previous/file)==load(previous/'source.json')['files'][file]
    old = load(f257/'verified.json')['splits']['train']['sha']
    assert digest(f257/'train.bin')==old
    return dict(code=digest(HERE/'recsa_contstory.py'),shards=shard_info(root),train=old,
                earlier=digest(previous/'source.json'))


def prepare(out,root):
    out.mkdir(parents=True,exist_ok=True)
    info = spec(root)
    if (out/'source.json').exists():
        assert all(load(out/'source.json')[k]==v for k,v in info.items())
        return
    f257 = path(root,257)
    text = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    jobs = [(f257,n,info['shards'][f'data{n}.json']) for n in SHARDS]
    with ProcessPoolExecutor(max_workers=3,mp_context=get_context('fork')) as workers:
        parts = list(workers.map(shard,jobs))
    freq = np.array(load(f257/'verified.json')['splits']['train']['frequencies'])
    selected,counts = select(parts,load(root/F534/'rows.json'),text,freq)
    print('selection',counts,flush=True)
    rows,panel = compose(selected,text)
    lex = dict(np.load(root/F534/'lex.npz'))
    annotations = labels(panel,lex)
    rep = annotations['cue']>=0
    print('pilot / report events',int(rep[:PILOT].sum()),int(rep[PILOT:].sum()),
          'stories',int(rep[:PILOT].any(1).sum()),int(rep[PILOT:].any(1).sum()),flush=True)
    from subword_common import write
    write(out/'rows.json',rows)
    np.savez(out/'panel.npz',**panel,**annotations)
    info.update(counts=counts,panel=digest(out/'panel.npz'),rows=digest(out/'rows.json'))
    write(out/'source.json',info)


if __name__=='__main__':
    import sys
    prepare(*map(Path,sys.argv[1:]))
