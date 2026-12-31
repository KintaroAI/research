"""F564. Move resumption and story endings to arbitrary phases of a fixed clock."""
import numpy as np
from recsa_contstory import BANK,GROUPS
from recsa_reconnect_data import END,eq
from recsa_protected_index import CENTERS
from recsa_wordbank import QUERY,OFFSET
from subword_common import digest,load
from recsa_lookback_policy import policy,issue,local


def timeline(panel,root,cfg):
    f=root/'exp_00257/001_corpus'
    base=np.memmap(f/'train.bin',mode='r',dtype='<u2')
    h=digest(f/'train.bin')
    assert h==load(f/'verified.json')['splits']['train']['sha']
    n=2176
    suffix=base[374_000_000:374_000_000+128*n].reshape(n,128)
    cfg['append']=h
    roads={tag:np.c_[panel[tag],suffix] for tag in GROUPS}
    rng=np.random.default_rng(5641)
    end=384+np.concatenate([rng.permutation(128) for _ in range(n//128)])
    rows=load(root/'exp_00558/001_protected/rows.json')
    remain=np.array([r['length']-r['cut'] for r in rows])
    assert (remain>=160).all() and (remain<=224).all()
    assert np.all(END-end>=BANK+32)
    for t in roads.values():
        eq(t[np.arange(n)[:,None],END+np.arange(-128,0)],panel['target'])
    for tag in GROUPS:
        for i,x in enumerate(roads[tag]):
            j=END-remain[i]
            assert np.array_equal(x[j:],roads['Intact'][i,j:])
    return roads,end,remain


def times(end):
    return END-end[:,None]+np.arange(0,512,32)


def windows(x,end):
    return x[:,CENTERS[:,None]+OFFSET],x[np.arange(len(x))[:,None,None],times(end)[:,:,None]+QUERY]


def prompt(x,end,n,address=None):
    start=times(end)
    row=np.arange(len(x))[:,None,None]
    tail=x[row,start[:,:,None]+np.arange(-n,32)]
    if address is not None:
        left=np.clip(address//8*8-60,0,BANK-128)
        assert n==32
        tail=np.concatenate((x[row,left[:,:,None]+np.arange(128)],tail),2)
    return tail.reshape(-1,tail.shape[2])


def visible(x,end,n):
    return x[np.arange(len(x))[:,None,None],times(end)[:,::4,None]+np.arange(-n,0)].reshape(-1,n)


def methods(r):
    localcost=local(r)
    past=(r['Local96']-r['Local512']).reshape(-1,4,32).sum(2)
    margin=(r['V96']-r['V512']).sum(1)
    calls=policy(margin[None],past[None])
    rules={'Local':localcost}
    for name in ('Always','History','Equal'):
        uses=calls[name][0]
        rules[name]=issue(localcost,r['Local96'],r['Tree'],uses)
        rules[name+'_calls']=uses
    return rules


def original(root):
    base=root/'exp_00558/001_protected'
    old=root/'exp_00563/001_lookback'
    ref=load(old/'verified.json')
    assert ref==load(old/'scores.json') and ref['setup']==digest(old/'setup.json')
    assert load(old/'setup.json')['f558']==digest(base/'verified.json')
    rows={}
    for tag,sha in ref['files'].items():
        assert sha==digest(old/(tag+'.npz'))
        assert digest(base/(tag+'.npz'))==load(base/'verified.json')['files'][tag]
        record=dict(np.load(base/(tag+'.npz')))
        prev=dict(np.load(old/(tag+'.npz')))
        for k in ('96','512'):
            x=prev[k]
            record['V'+k]=(x[:,:,1]-x[:,:,0])/np.log(2)
        for key,x in methods(record).items():
            eq(x,prev[key])
            record[key]=x
        rows[tag]=record
    return rows,digest(old/'verified.json')
