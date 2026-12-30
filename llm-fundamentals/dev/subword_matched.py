"""F281. One 64-ID passage, two 16-ID queries. No model scores or target labels."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from tokenizers import Tokenizer
import tokenizers

from audit257 import load,digest
from story_corpus import BASE,canonical
from synopsis_gallery import HEROES
from subword_corpus import write

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00269-subword-matched.json'
SEED, BATCH, REQUIRED = 2811,256,1040
VIEWS = ('Passage','Next','Synopsis')


def inputs(f257,f278,cache):
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    manifest = load(cache/'manifest.json')
    codec = load(f257/'setup.json')
    assert manifest['code']==digest(HERE/'story_corpus.py')
    assert digest(cache/'manifest.json')==codec['manifest']
    for path in (f257,f278):
        prior = load(path/'verified.json')
        assert prior==load(path/'scores.json') and prior['decision']=='success'
        assert prior['setup']==digest(path/'setup.json')
    assert load(f278/'setup.json')['f257']==digest(f257/'verified.json')
    assert digest(f278/'inputs.npz')==load(f278/'verified.json')['raw']['inputs.npz']
    for name,h in codec['artifacts'].items():
        assert digest(f257/name)==h
    for split in ('train','report','validation'):
        assert digest(cache/(split+'.bin'))==manifest[split]['sha']
    for index in [0,49,*range(2,22)]:
        file = f'data{index:02d}.json'
        assert digest(BASE/file)==manifest['shards'][file]
    modules = ['story_corpus','subword_corpus','audit257','synopsis_gallery','subword_matched',
               'test_subword_matched','audit281']
    return dict(spec_sha256=digest(SPEC),f257=digest(f257/'verified.json'),f278=digest(f278/'verified.json'),
                manifest=codec['manifest'],numpy=np.__version__,tokenizers=tokenizers.__version__,
                code={k:digest(HERE/(k+'.py')) for k in modules})


def forbidden(f278):
    bad = set()
    with np.load(f278/'inputs.npz') as data:
        assert len(data.files)==8
        for block in data.values():
            seq = np.ascontiguousarray(block,dtype='<u2')
            grams = np.lib.stride_tricks.sliding_window_view(seq,16,axis=-1)
            bad.update(grams.view('V32').ravel().tolist())
    assert len(bad)>100000 and all(len(x)==32 for x in bad)
    return bad


def accept(story,summary,excluded,used):
    if len(story)<112 or len(summary)<16:
        return 'short'
    x = np.asarray(story[32:112],dtype='<u2').tobytes()
    p,a,b = x[:128],x[128:],np.asarray(summary[:16],dtype='<u2').tobytes()
    if a==b or any(p[j:j+32] in (a,b) for j in range(0,98,2)):
        return 'copy'
    if any(u in bank for u,bank in zip((p,a,b),used,strict=True)):
        return 'duplicate'
    if b in excluded or any(x[j:j+32] in excluded for j in range(0,130,2)):
        return 'overlap'
    for seq,bank in zip((p,a,b),used,strict=True):
        bank.add(seq)
    return p,a,b


def original_prefix(manifest):
    seen = set()
    for shard,split in [(0,'validation'),(49,'report')]:
        goal = len(seen)+manifest[split]['used']
        for r in load(BASE/f'data{shard:02d}.json'):
            s = r['story'].strip()
            if s:
                seen.add(canonical(s))
            if len(seen)==goal:
                break
        assert len(seen)==goal
    return seen


def stream(cache):
    """Verify every text including separators against the original F146 bytes."""
    seen = original_prefix(load(cache/'manifest.json'))
    with (cache/'train.bin').open('rb') as f:
        for shard in range(2,22):
            candidates = []
            for j,r in enumerate(load(BASE/f'data{shard:02d}.json')):
                text = r['story'].strip()
                key = canonical(text)
                if not text or key in seen:
                    continue
                seen.add(key)
                target = (b'\n\n' if f.tell() else b'')+text.encode()
                assert f.read(len(target))==target
                q = (r['summary'] or '').strip()
                name,space,_ = q.partition(' ')
                if space and name in HEROES:
                    candidates.append((j,HEROES.index(name),text,q))
            yield shard,candidates,f.tell()


def draw(buckets,need=REQUIRED,size=BATCH):
    rng = np.random.default_rng(SEED)
    order = []
    for k,rows in enumerate(buckets):
        ix = rng.permutation(len(rows))[:len(rows)//size*size]
        order.extend((k,part) for part in ix.reshape(-1,size))
    rng.shuffle(order)
    if len(order)<need:
        raise ValueError('insufficient complete matched batches')
    use = [(hero,buckets[hero][i]) for hero,indices in order[:need] for i in indices]
    result = {}
    for key,ix in [('hero',None),('shard',0),('row',1)]:
        result[key] = np.asarray([h if ix is None else row[ix] for h,row in use],
                                 dtype='<u4').reshape(need,size)
    for k,name in enumerate(VIEWS,2):
        result[name] = np.frombuffer(b''.join(row[k] for h,row in use),
                                     dtype='<u2').reshape(need,size,-1)
    return result


def collect(f257,f278,cache):
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    ban = forbidden(f278)
    used = [set() for _ in range(3)]
    counts = Counter()
    buckets = [[] for _ in HEROES]
    for shard,rows,offset in stream(cache):
        for start in range(0,len(rows),512):
            batch = rows[start:start+512]
            texts = tok.encode_batch_fast([v[2] for v in batch])
            summaries = tok.encode_batch_fast([v[3] for v in batch])
            for (j,k,_,_),x,y in zip(batch,texts,summaries,strict=True):
                result = accept(x.ids,y.ids,ban,used)
                if isinstance(result,str):
                    counts[result] += 1
                else:
                    buckets[k].append((shard,j,*result))
                    counts['accepted'] += 1
        groups = sum(len(b)//BATCH for b in buckets)
        print(shard,offset,groups,dict(counts),flush=True)
        if groups>=REQUIRED:
            break
    return draw(buckets),dict(end=shard,bytes=offset,groups=groups,selection=dict(counts),
                              rows=list(map(len,buckets)),grams=len(ban))


def ranking(m):
    assert m.shape[1:]==(4,4) and np.isfinite(m).all()
    def hits(a):
        v = a>=a.max(2,keepdims=True)-1e-9
        return float((v/v.sum(2,keepdims=True)).diagonal(axis1=1,axis2=2).mean())
    a,b = hits(m),hits(m.transpose(0,2,1))
    return dict(forward=a,backward=b,estimate=(a+b)/2)


def lexical(q,p):
    def bag(x,tokens):
        z = (x[:,:,None]==tokens).sum(1)
        return z/np.linalg.norm(z,axis=1,keepdims=True)
    sims = []
    for x,y in zip(q.reshape(-1,4,16),p.reshape(-1,4,64),strict=True):
        tokens = np.union1d(x,y)
        sims.append(bag(x,tokens) @ bag(y,tokens).T)
    return ranking(np.asarray(sims))


def controls():
    x = np.arange(112)
    y = np.arange(120,136)
    used = [set() for _ in range(3)]
    assert accept(x,y[:15],set(),used)=='short'
    assert accept(x,x[80:96],set(),used)=='copy'
    assert accept(x,y,{x[-16:].astype('<u2').tobytes()},used)=='overlap'
    r = accept(x,y,set(),used)
    assert [len(v) for v in r]==[128,32,32]
    assert accept(x,y,set(),used)=='duplicate'
    groups = [[(k,j,*r) for j in range(17)] for k in (1,2)]
    a,b = (draw(groups,4,8) for _ in range(2))
    assert all(np.array_equal(b[k],v) for k,v in a.items())
    assert (a['hero']+1==a['shard']).all() and (a['hero']==a['hero'][:,:1]).all()
    assert a['Passage'].dtype==np.uint16 and np.array_equal(a['Passage'][0,0],x[32:96])
    assert len(set(zip(a['shard'].ravel(),a['row'].ravel())))==32
    known = np.eye(4)[None]
    assert ranking(known)['estimate']==1 and ranking(known*0)['estimate']==.25
    assert ranking(np.roll(known,1,axis=-1))['estimate']==0
    counts = dict(sources=20,corpus=3,known=3,screen=4,draw=2,text=2)
    return [dict(group=k,metric='errors',value=0,count=v) for k,v in counts.items()]


def main(mode,out,f257,f278,cache):
    assert mode in ('preflight','run','verify')
    out.mkdir(parents=True,exist_ok=True)
    setup = inputs(f257,f278,cache)
    setup['observations'] = controls()
    first = next(stream(cache))[1][0]
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    for text in first[2:]:
        assert tok.decode(tok.encode(text).ids)==text
    if mode=='preflight':
        return write(out/'setup.json',setup)
    assert setup==load(out/'setup.json')
    fields,support = collect(f257,f278,cache)
    path = out/'pairs.npz'
    if mode=='run':
        with path.open('xb') as f:
            np.savez(f,**fields)
    else:
        with np.load(path) as ref:
            assert set(ref)==set(fields)
            for key,v in fields.items():
                np.testing.assert_array_equal(v,ref[key])
    checks = {k:lexical(fields[k][:16],fields['Passage'][:16]) for k in VIEWS[1:]}
    result = dict(setup=digest(out/'setup.json'),decision='success',raw=digest(path),
                  lexical=checks,support=support)
    print(result,flush=True)
    if mode=='run':
        write(out/'scores.json',result)
    else:
        assert load(out/'scores.json')==result
        write(out/'verified.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==6
    main(sys.argv[1],*map(Path,sys.argv[2:]))
