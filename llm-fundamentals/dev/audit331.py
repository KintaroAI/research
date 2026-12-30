"""Independent CPU decoding, retrieval and word averages for F331."""
from pathlib import Path
import sys
import numpy as np

from audit257 import digest,load
from audit328 import recount
from widerate_data import dictionary


def unpack(x,width):
    bits=np.unpackbits(x,axis=1,bitorder='little').reshape(len(x),-1,width)
    return bits@(2**np.arange(width))


def normalized(x):
    return x/np.sqrt((x*x).sum(-1,keepdims=True))


def averages(x,d,r,raw):
    pos=d['pos'].ravel()
    word=d['word'].ravel()+np.arange(768)%8*4
    z=np.zeros((2,2,32,512))
    i=(pos==11).astype(int)
    for j in range(2):
        np.add.at(z[j],(i,word),x[j])
    np.testing.assert_allclose(z/12,raw,rtol=0,atol=1e-12)
    z=normalized(z)
    scores=z@z[:,::-1].swapaxes(-2,-1)
    hit=np.zeros((2,2,32))
    for j,q,k in np.ndindex(hit.shape):
        row=scores[j,q,k].copy()
        row[k]=-2
        cut=sorted(row)[-3]
        tie=abs(row-cut)<=1e-9
        over=row>cut+1e-9
        correct=np.arange(32)//4==k//4
        hit[j,q,k]=np.sum(correct*(over+tie*(3-over.sum())/tie.sum()))/3
    np.testing.assert_allclose(hit.mean((1,2)),r['precision'])
    np.testing.assert_allclose(hit.reshape(2,2,8,4).mean((1,3)),r['classes'])


def main(out,root):
    r=load(out/'scores.json')
    assert r==load(out/'verified.json') and r['setup']==digest(out/'setup.json')
    for k in ('messages','traces'):assert digest(out/(k+'.npz'))==r[k]
    raw=dict(np.load(out/'messages.npz'))
    traces=dict(np.load(out/'traces.npz'))
    d=dict(np.load(root/'exp_00328/001_fresh/panel.npz'))
    book=np.fromfile(root/'exp_00286/001_keyrate'/dictionary('Synopsis',48),'<f2').reshape(32,4096,16)
    ids=unpack(raw['Fit'],12)
    x=book[np.arange(32),ids].astype(float).reshape(1536,512)
    center=np.load(root/'exp_00310/001_breadth/Synopsis.npz')['center']
    full=raw['Full'].view('<f2').astype(float)-center
    features={'Fit':normalized(x),'Full':normalized(full),'Soft':normalized(raw['Soft'].astype(float))}
    for k in ('Adjacent','Initial','Rotated'):
        words=unpack(raw[k],9)
        assert np.all(np.diff(words,axis=1)>0)
        features[k]=np.eye(512)[words].sum(1)
    for k in [*features,'Literal']:
        if k=='Literal':
            a=ids.reshape(2,768,-1)
            sim=np.stack([(e[None]==e[:,None]).sum(-1).astype(float) for e in a])
        else:
            a=features[k].reshape(2,768,-1)
            sim=a@a.swapaxes(1,2)
        tr=recount(sim,d)
        np.testing.assert_allclose(tr,traces[k],atol=1e-12,rtol=0)
        for u,b in zip(tr,('intact','neutral'),strict=True):
            v=r['views'][k][b]
            np.testing.assert_allclose(u.mean(1),[v['local']['estimate'],v['precision']])
            np.testing.assert_allclose(u[0].reshape(48,-1).mean(1),v['local']['episodes'])
        if k in r['aggregates']:averages(a,d,r['aggregates'][k],traces[k+'Means'])
    print('F331 independent CPU recount passed',r['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
