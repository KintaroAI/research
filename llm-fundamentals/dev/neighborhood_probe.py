"""F331. Cross-position averages are a supervised probe of an unsupervised feature."""
import numpy as np
from breadth_probe import delta
import fresh_gallery as fg

def averages(x,d):
    labels=(np.arange(768)%8*4+d['word'].ravel())
    pos=d['pos'].ravel()
    assert x.shape[:2]==(2,768)
    means=np.empty((2,2,32,x.shape[-1]))
    for i,q in enumerate((4,11)):
        for w in range(32):
            at=(pos==q)&(labels==w)
            assert at.sum()==12
            means[:,i,w]=x[:,at].mean(1,dtype='f8')
    return means


def average_score(means):
    norm=np.linalg.norm(means,axis=-1,keepdims=True)
    assert np.all(norm>0)
    x=means/norm
    sim=x@x[:,::-1].swapaxes(-1,-2)
    choices=np.arange(32)
    mask=~np.eye(32,dtype=bool)
    groups=choices[:,None]//4==choices//4
    yes=np.tile(groups[mask].reshape(32,31),(4,1))
    scores=fg.topk(sim[:,:,mask].reshape(-1,31),yes,3).reshape(2,2,32)
    return dict(precision=scores.mean((1,2)).tolist(),classes=scores.reshape(2,2,8,4).mean((1,3)).tolist())


def decisions(views,used,peak):
    primary=views['Adjacent']
    across=primary['intact']
    local=across['local']
    refs={k:views[k]['intact'] for k in ('Initial','Rotated','Counts','Trigram')}
    refs['neutral']=primary['neutral']
    paired={k:delta(local,v['local']) for k,v in refs.items()}
    def pass_at(y):
        return (y(local)>.125 and all(y(row)>(-.05 if k=='Counts' else 0) for k,row in paired.items()))
    p=across['precision']
    checks=dict(score=local['estimate']>=.25,point=pass_at(lambda x:x['estimate']),
                groups=sum(q>.125 for q in across['local_classes'])>=6,
                pool=sum(q>36/372 for q in across['classes'])>=6,
                level=p>max(36/372,refs['neutral']['precision'],refs['Rotated']['precision']),
                margin=p>=refs['Counts']['precision']-.05,
                active=used>=128,peak=peak<=.05)
    bounds=pass_at(lambda x:x['ci95'][0])
    return dict(decision='negative' if not all(checks.values()) else 'success' if bounds else 'inconclusive',
                checks={**checks,'bounds':bounds},paired=paired,used=used,peak=peak)


def controls(d):
    oracle=np.tile(np.eye(8),(2,2,4,1)).reshape(2,2,4,8,8).swapaxes(2,3).reshape(2,2,32,8)
    assert average_score(oracle)['precision']==[1.,1.]
    np.testing.assert_allclose(average_score(np.ones_like(oracle))['precision'],3/31)
    labels=np.arange(768)%8*4+d['word'].ravel()
    np.testing.assert_array_equal(averages(np.stack([np.eye(8)[labels//4]]*2),d),oracle)
    fg.controls(d)
