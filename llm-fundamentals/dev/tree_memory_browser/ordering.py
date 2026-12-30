"""Build the shuffled-passage explorer from F359's prediction scores."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
from site_core import HERE,experiment,checked,require,read,layout

F359='00a767b8e527f9ec2c0ff93ee8e652a22d76118d939fdc69f130846dbb50bf72'
F369='26466e52a006f2fb5b4648f28a9f362c549996380ab68fb0c98acc35aae4cde9'
N=192
PATHS=np.asarray(list(permutations(range(4))))


def rank(z,ranks,ref):
    values=np.stack([np.sort(z[:,p[:-1],p[1:]],axis=1).sum(1) for p in PATHS],axis=1)
    ix=values.argmax(1)
    pos=np.take_along_axis(ranks.astype(int),PATHS[ix],axis=1)
    require(int((pos==np.arange(4)).all(1).sum())==ref['count'],'Exact orders differ')
    require(abs((np.diff(pos,axis=1)==1).mean()-ref['rates']['edges'])<1e-10,'Edges differ')
    return dict(paths=ix[:N].tolist(),rates=ref['rates'],
                scores=z[:N].round(6).tolist())


def build(root):
    p,r,c=experiment(root,359,'ordering',F359)
    src,_,meta=experiment(root,257,'corpus',c['f257'])
    pieces=[bytes.fromhex(x) for x in read(checked(src/'pieces.json',meta['artifacts']['pieces.json']))]
    def text(ids):return b''.join(pieces[j] for j in ids).decode(errors='replace')
    q,lm,setup=experiment(root,369,'chronology',F369)
    require(setup['f359']==F359,'Dense comparison used a different panel')
    output={}
    for name,records in r['results'].items():
        a=np.load(checked(p/(name+'.npz'),r['raw'][name]))
        n=len(a['ids'])
        require(n>=N,'Too few cases')
        data=dict(n=n,text=[[text(t) for t in w] for w in a['ids'][:N]],path={},origins=a['pos'][:N].tolist(),
                  truth=a['perm'][:N].argsort(axis=1).tolist(),rows=(a['rows'][:N]+1).tolist())
        for model in r['reads'][name]:
            key=name+'-'+model
            with np.load(checked(p/(key+'.npz'),r['raw'][key])) as z:
                for t in z:
                    if t=='pieces':continue
                    ref=records[t[:7]]['views'][t[7:]]
                    data['path'][t]=rank(z[t],a['perm'],ref)
        require(len(data['path'])==30,'Missing forecasts')
        # Recompute all dense choices directly from per-ID costs.
        with np.load(checked(q/(name+'.npz'),lm['raw'][name])) as z:
            ids=a['perm']
            v=z['cost'].astype(float).reshape(-1,24,4,16)
            pairs=v.copy()
            for j,order in enumerate(PATHS):
                for t in (2,3):
                    prefix=(PATHS[:,:2]==order[t-1:t+1]).all(1)
                    pairs[:,j,t]=v[:,np.flatnonzero(prefix)[0],1]
            for field,price in [('Full',v),('Boundary',v[:,:,:,:4]),('Inside',v[:,:,:,4:]),
                                ('Pairs',pairs),('PairsInside',pairs[:,:,:,4:])]:
                cost=price.sum((2,3))
                ix=cost.argmin(1)
                np.testing.assert_array_equal(PATHS[ix],z[field])
                correct=(np.take_along_axis(ids,z[field],1)==np.arange(4)).all(1)
                ref=lm['panels'][name]['methods'][field]
                require(int(correct.sum())==ref['count'],'Reader total mismatch')
                data['path'][field]=dict(paths=ix[:N].tolist(),rates=ref['rates'],
                                         cost=cost[:N].round(4).tolist())
        output[name]=data
    return dict(panels=output,paths=PATHS.tolist())


if __name__=='__main__':
    result=layout('Can the tree put a story back in order?','F359 and F369 · Ordered fragments',
         (HERE/'ordering.html').read_text(),build(Path(sys.argv[1])),(HERE/'ordering.js').read_text())
    Path(sys.argv[2]).write_text(result,encoding='utf-8')
