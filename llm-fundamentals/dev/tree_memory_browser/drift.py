"""Compare F364's addresses and the exact text at each of four child slots."""
from pathlib import Path
import sys
import numpy as np
from site_core import HERE,experiment,read,checked,require,layout

F364='3bb0794e35f6ef60d1956c74ce38356e9de77e6cc06146b1a1efb1d54de5f031'
LABELS={'Direct':'Project the parent','Reopen':'Project recovered children',
        'Shortcut':'Predict recovered keys','Source':'Predict original keys',
        'Reencode':'Read text and encode again','Original':'Save original keys'}


def unit(x):
    x=x.astype('f8')
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def build(root):
    q,s,c=experiment(root,364,'reencode',F364)
    p,_,a=experiment(root,257,'corpus',c['f257'])
    vocab=[bytes.fromhex(b) for b in read(checked(p/'pieces.json',a['artifacts']['pieces.json']))]
    def unpack(z):
        return {k:bytes(vocab[k]).decode(errors='replace') for k in np.unique(z).tolist()}
    raw=s['raw']
    d=dict(np.load(checked(q/'trace.npz',raw['trace'])))
    intact=(d['ids']==d['read']).all(1)
    require(int(intact.sum())==s['report']['intact'],'Wrong intact count')
    packet=(d['ids']==d['read']).reshape(-1,16).all(1)
    def angles(tag):
        y=unit(d['Key'+tag])
        z=(y*unit(d['KeyOriginal'])).sum(1)
        require(abs(z[packet].mean()-s['similarity']['Key'][tag]['intact'])<1e-10,'Cosines differ')
        return z.reshape(-1,4)[:1024].round(5).tolist()
    modes={}
    # The first bank is self-contained. Aggregate scores use all eight banks.
    for mode,name in LABELS.items():
        z=dict(np.load(checked(q/(mode+'.npz'),raw[mode])))
        c=s['hits'][mode]
        hits=z['ids']==(np.arange(8192)%1024)[:,None,None]
        require(float(hits[:,:,0].mean())==c['first'] and float(hits.any(2).mean())==c['ten'],
                'Top-one or ten mismatch')
        for tag,m in [('intact',intact),('damaged',~intact)]:
            require(int(hits[m,:,0].sum())==c['subsets'][tag]['hits'],'Subset mismatch')
        scores=unit(d['query'][:4096])@unit(z['keys'][:1024]).T
        first=scores.argmax(1)
        np.testing.assert_array_equal(first,z['ids'][:1024,:,0].ravel())
        ranks=(scores>scores[np.arange(4096),np.arange(4096)//4,None]).sum(1)+1
        np.testing.assert_array_equal(ranks<=10,hits[:1024].any(2).ravel())
        modes[mode]=dict(name=name,first=first.tolist(),ranks=ranks.tolist(),rate=c['first'],
                         ten=c['ten'],clean=c['subsets']['intact']['hits']/(4*int(intact.sum())))
    x,y=[d[k][:1024] for k in ('ids','read')]
    return dict(keys=modes,ids=x.tolist(),read=y.tolist(),vocab=unpack(np.stack([x,y])),
                reopen=angles('Reopen'),rewrite=angles('Reencode'))


if __name__=='__main__':
    page=layout('Same text, different search results','F361 and F364 · Search keys',
        (HERE/'drift.html').read_text(),build(Path(sys.argv[1])),(HERE/'drift.js').read_text())
    Path(sys.argv[2]).write_text(page,encoding='utf-8')
