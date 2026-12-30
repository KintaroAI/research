"""Reconstruct every F344, F345 and F354 two-sided decision for the offline browser."""
import sys
from pathlib import Path
import numpy as np
from site_core import experiment,read,checked,layout,require,HERE

F354='2f7274b16184ecf6c157edd7236715b54860e41fc803fdb31ae5d8e6d993edbd'
F345='7b171f6790aaba99cf7e5949a51a65955f2741ef2802f02730af1edaaefbb84e'
F344='bad6adf79fe7011a31b16a7d7fbf56680ce8ffd4e3eadfc9f41b202e779a446e'


def choices(raw,rev,keep):
    a,b,y=(v.astype('f8').reshape(-1,4,512)[keep] for v in (raw['pred'],rev['reverse'],raw['other']))
    # Rows are B and C, then the two requests, then the two available answers.
    queries=np.stack([np.stack([a[:,1],b[:,1]],1),np.stack([b[:,2],a[:,2]],1)],1)
    targets=np.stack([y[:,[0,2]],y[:,[1,3]]],1)
    score=np.einsum('nsrd,nsad->nsra',queries,targets)
    delta=score[...,0]-score[...,1]
    wins=delta*np.array([1.,-1.])
    require((np.abs(delta)>1e-9).all(),'A tie needs a dedicated display')
    return score,wins>0


def verify(wins,v):
    stats=dict(left=wins[:,:,0].mean(),right=wins[:,:,1].mean(),both=wins.all(-1).mean(),
               balanced=wins.mean(),flips=(wins[:,:,0]==wins[:,:,1]).mean())
    for key,value in stats.items():
        require(abs(value-v[key]['estimate'])<1e-10,'Inconsistent '+key)
    return stats


def build(root):
    path,r,c=experiment(root,344,'direction',F344)
    ref,s,_=experiment(root,332,'align',c['f332'])
    corp,d,meta=experiment(root,257,'corpus',c['f257'])
    vocab=[bytes.fromhex(t) for t in read(checked(corp/'pieces.json',meta['artifacts']['pieces.json']))]
    report=np.fromfile(checked(corp/'report.bin',d['splits']['report']['sha']),'<u2')
    words=report[np.arange(2048)[:,None]*768+np.arange(64)]
    text=[[b''.join(vocab[j] for j in piece) for piece in row.reshape(4,16)] for row in words]
    kept=np.array([b'\n\n' not in b''.join(row) for row in text])
    require(kept.sum()==c['kept']==1348,'Unexpected window count')
    cases=[[x.decode('utf-8',errors='replace') for x in text[i]] for i in np.where(kept)[0]]
    models={}
    def add(k,a,b,v):
        np.testing.assert_array_equal(kept,b['keep'])
        np.testing.assert_array_equal(words,a['ids'])
        scores,wins=choices(a,b,kept)
        models[k]=dict(stats=verify(wins,v),scores=scores.round(12).tolist())
    for k in ('Mixed','Sibling','Paired','Copy'):
        a=np.load(checked(ref/(k+'.npz'),s['raw'][k]))
        b=np.load(checked(path/(k+'.npz'),r['raw'][k]))
        add(k,a,b,r['views'][k])
    after,results,config=experiment(root,345,'twoside',F345)
    require(config['f344']==F344,'Direction test differs')
    for k in ('Ordered','Coin'):
        a=np.load(checked(after/(k+'.npz'),results['raw'][k]))
        add(k,a,a,results['directions'][k])
    study,new,bound=experiment(root,354,'relative',F354)
    require(bound['f345']==F345,'Source F345 mismatch')
    for k in ('Split','Noise'):
        a=np.load(checked(study/(k+'.npz'),new['raw'][k]))
        add(k,a,a,new['assignment'][k]['scores'])
    for k,m in models.items():
        t=np.asarray(m['scores'])
        good=t[:,:,0,0]+t[:,:,1,1]
        bad=t[:,:,0,1]+t[:,:,1,0]
        require((np.abs(good-bad)>1e-9).all(),'Tied assignment needs a display')
        m['stats']['paired']=float((good>bad).mean())
        if k in new['assignment']:
            s=new['assignment'][k]['scores']
            require(abs(m['stats']['paired']-s['relative']['estimate'])<1e-9,'Assignment mismatch')
            m['stats']['displaced']=s['displaced']['estimate']
    return dict(models=models,cases=cases,source=(np.flatnonzero(kept)+1).tolist())


if __name__=='__main__':
    data=build(Path(sys.argv[1]))
    html=layout('Can the tree tell past from future?','F344, F345 and F354 · Direction',
                (HERE/'direction.html').read_text(),data,(HERE/'direction.js').read_text())
    Path(sys.argv[2]).write_text(html,encoding='utf-8')
