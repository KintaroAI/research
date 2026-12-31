"""F558. Fresh open stories on the same background as F543."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tokenizers import Tokenizer
import numpy as np
import recsa_contstory as src
from audit257 import digest,load
from story_corpus import canonical

F543='exp_00543/001_continuous'


def excluded(root):
    base=root/F543
    s=load(base/'source.json')
    assert load(base/'setup.json')['source']==digest(base/'source.json')
    assert load(base/'verified.json')['setup']==digest(base/'setup.json')
    assert s['panel']==digest(base/'panel.npz') and s['rows']==digest(base/'rows.json')
    previous=load(base/'rows.json')+load(root/src.F534/'rows.json')
    with np.load(base/'panel.npz') as f:
        return previous, set(map(bytes,f['target']))


def shard(args):
    n,sha,base,prior=args
    path=src.BASE/f'data{n}.json'
    assert digest(path)==sha
    tokenizer=Tokenizer.from_file(str(base/'tokenizer.json'))
    end=src.endings(base)
    docs=load(path)
    items=[]
    for j in np.random.default_rng(5581+n).permutation(len(docs)):
        t=docs[j]['story'].strip()
        x=np.asarray(tokenizer.encode(t,add_special_tokens=False).ids,dtype='<u2')
        cut=src.trailing(x,end)
        if cut is not None and bytes(x[-128:]) not in prior:
            items.append((dict(shard=n,index=int(j),doc=canonical(t).hex(),cut=cut,length=len(x)),x))
            if len(items)==1000:
                return items
    raise ValueError('insufficient stories')


def prepare(out,root):
    out.mkdir(parents=True,exist_ok=True)
    source=src.spec(root)
    previous,prior=excluded(root)
    source.update(generator=digest(Path(__file__)),f543=digest(root/F543/'verified.json'))
    if (out/'source.json').exists():
        assert all(load(out/'source.json')[k]==v for k,v in source.items())
        return
    base=src.path(root,257)
    jobs=[(n,source['shards'][f'data{n}.json'],base,prior) for n in src.SHARDS]
    with ProcessPoolExecutor(max_workers=3,mp_context=get_context('fork')) as workers:
        parts=list(workers.map(shard,jobs))
    freq=np.array(load(base/'verified.json')['splits']['train']['frequencies'])
    text=np.memmap(base/'train.bin',mode='r',dtype='<u2')
    selected,counts=src.select(parts,previous,text,freq)
    rows,panel=src.compose(selected,text)
    notes=src.labels(panel,dict(np.load(root/src.F534/'lex.npz')))
    from subword_common import write
    write(out/'rows.json',rows)
    np.savez(out/'panel.npz',**panel,**notes)
    source.update(counts=counts,panel=digest(out/'panel.npz'),rows=digest(out/'rows.json'))
    write(out/'source.json',source)
    print('Fresh histories',counts,'labeled events',int((notes['cue']>=0).sum()))


if __name__=='__main__':
    import sys
    prepare(*map(Path,sys.argv[1:]))
