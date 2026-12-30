"""Compare ordering scores and replay the F384 routing decision offline."""
from itertools import permutations
from pathlib import Path
import sys
import numpy as np
from site_core import HERE,experiment,checked,require,layout

F366='6db59cd0c47ac69effb7b122c16737cc199f609265eb4602786331ad3a631549'
F379='6dc6256cb885e4d384d39ee94d52a71243a7fca1236a83b9bbeda8e58be8d710'
F384='911820dd2fc27c8069132583245ba795a6ff8327ae36e32f0af1a9ebc2111140'
ORDER=np.array(list(permutations(range(4))))
PANELS=['Contiguous','Gap8','Gap','Gap32','Sentence']


def statistics(x,perm,expected):
    ix=x.argmax(1)
    ranks=np.take_along_axis(perm.astype(int),ORDER[ix],axis=1)
    hit=(ranks==np.arange(4)).all(1)
    edges=(np.diff(ranks,axis=1)==1).mean()
    require(np.isfinite(x).all(),'Nonfinite scores')
    require(abs(float(hit.mean())-expected['exact'])<1.e-12 and
            abs(float(edges)-expected['edges'])<1.e-12,'Ordering mismatch')
    return hit


def totals(x):
    return np.sort(x[:,ORDER[:,:3],ORDER[:,1:]],axis=2).sum(2)


def data(root):
    f,a,_=experiment(root,366,'distance',F366)
    g,b,_=experiment(root,379,'arrange',F379)
    p,c,setup=experiment(root,384,'switchboard',F384)
    require(setup['f379']==F379,'Wrong reader')
    names=['Split','Near','Blend','Far','Stage','Link']
    ref={j:[] for j in names}
    for part in PANELS:
        with np.load(checked(g/(part+'.npz'),b['raw'][part])) as z:
            perm=z['perm']
            with np.load(checked(f/(part+'.npz'),a['raw'][part])) as other:
                require(np.array_equal(z['ids'],other['ids']),'Different stories')
                require(np.array_equal(perm,other['perm']),'Different shuffles')
            for k in names:
                if k in ('Link','Stage'):
                    expected=b['views'][part][k]
                    v=z['s'+k]
                else:
                    label=k+'-order'
                    expected=a['views'][part]['Student'][k]['rates']
                    with np.load(checked(f/(label+'.npz'),a['raw'][label])) as q:
                        v=totals(q[part+'-Student-'+k])
                statistics(v,perm,expected)
                ref[k].append([expected['exact'],expected['edges']])
    result=dict(ref=ref,threshold=c['calibration']['threshold'],tasks={})
    for part in ('Contiguous','Gap'):
        with np.load(checked(p/(part+'.npz'),c['raw'][part])) as z:
            perm=z['perm']
            a,b=z['local'],z['link']
            r=c['rates'][part]
            u,v=statistics(a,perm,r['Split']),statistics(b,perm,r['Link'])
            h=a.max(1)
            mask=h>=result['threshold']
            require(np.array_equal(np.where(mask,u,v),
                    statistics(np.where(mask[:,None],a,b),perm,r['Switch'])),'Mismatch')
            require(len(h)==3840,'Unexpected panel size')
            result['tasks'][part]=[h.tolist(),u.astype(int).tolist(),v.astype(int).tolist()]
    return result


if __name__=='__main__':
    result=data(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(layout('When do the pieces fit together?', 'Prediction distance',
        (HERE/'distances.html').read_text(),result,(HERE/'distances.js').read_text()))
