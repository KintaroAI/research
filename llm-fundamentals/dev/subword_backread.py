"""F322. Cross three frozen eight-subword interfaces on the actual first archive."""
from pathlib import Path
import sys

import numpy as np
import torch

import subword_edits as leaf
import subword_prevention as fit
from subword_common import HERE,bind,digest,load,observations,write
from subword_integrity import store

SPEC = HERE.parent/'tasks/00310-subword-backread.json'
MODULES = [*fit.MODULES,*leaf.MODULES,'subword_backread','test_subword_backread','audit322']
N = 16384


def inputs(f257,f259,f311,f314,f320):
    meta = bind(f257,SPEC,MODULES)
    assert '3090' in meta['device']==load(f259/'setup.json')['device']
    files = dict(Old=f259/'Mean',Eight=f314/'Eight',Dual=f320/'Dual')
    for k,path,arm in [('f259',f259,'Mean'),('f311',f311,None),
                       ('f314',f314,'Eight'),('f320',f320,'Dual')]:
        setup,check = load(path/'setup.json'),load(path/'verified.json')
        assert check==load(path/'scores.json') and check['setup']==digest(path/'setup.json')
        for key in meta.keys()&setup.keys():
            if key.startswith('f') and key[1:].isdigit():
                assert meta[key]==setup[key]
        assert setup['f257']==meta['f257']
        for key in meta['code'].keys()&setup['code'].keys():
            assert meta['code'][key]==setup['code'][key]
        meta[k] = digest(path/'verified.json')
        if arm:
            v = check['updates'][arm]
            assert v['raw']==digest(path/(arm+'.npz')) and v['weights']==digest(path/(arm+'.pt'))
            if k!='f259':
                assert check['decision']=='success'
        else:
            assert check['decision']=='success' and check['raw']['membership']==digest(path/'membership.npz')
    with np.load(f311/'membership.npz') as saved:
        seen = saved['windows']
    assert seen.dtype==bool and seen.shape==(N,) and seen.sum()==7637
    with np.load(f259/'Mean.npz') as z:
        ids,wire,base = z['ids'],z['wire'],z['pred'][:2]
    original = np.fromfile(f257/'report.bin',dtype='<u2')
    np.testing.assert_array_equal(ids,original[120*np.arange(N)[:,None]+np.arange(8)])
    assert (base[0,~seen]==ids[~seen]).all(1).sum()==8477
    return meta,files,ids,wire,base,seen


def send(model,ids):
    # Only save the two-vector transmission. Discard the text buffer.
    source = ids.copy()
    wire = leaf.send(model,source,None).copy()
    source.fill(0)
    assert wire.dtype==np.uint8 and wire.shape==(len(ids),1024)
    assert np.isfinite(wire.view('<f2')).all()
    return wire


def classify(row,contrasts):
    passed = [row['exact']/row['n']>=.90,
              (row['tokens']-row['donor'])/(8*row['n'])>=.30,
              contrasts['Old']['ci95'][0]>-.05,contrasts['Eight']['ci95'][0]>.5]
    return 'success' if all(passed) else 'negative'


def boundaries():
    for exact,gap,a,b,ok in [(90,240,-.049,.501,True),(89,240,0,1,False),
                             (90,239,0,1,False),(90,240,-.05,1,False),(90,240,0,.5,False)]:
        res = classify(dict(n=100,exact=exact,tokens=720,donor=720-gap),
                       dict(Old=dict(ci95=[a,1]),Eight=dict(ci95=[b,1])))
        assert (res=='success')==ok


def qualify(meta,files,models,ids,wire,base):
    original = models['Old']
    np.testing.assert_array_equal(send(original,ids),wire)
    np.testing.assert_array_equal(leaf.read(original,wire,None),base[0])
    np.testing.assert_array_equal(leaf.read(original,np.roll(wire,N//2,0),None),base[1])
    cross = {}
    for label,m in models.items():
        if label!='Old':
            with np.load(files[label].with_suffix('.npz')) as saved:
                records = saved['ids'].reshape(-1,8)
                pred = saved['pred'][0,0].reshape(-1,8)
                assert records.shape==pred.shape==(N,8)
                replay = leaf.read(m,send(m,records),None)
                cross[label] = float((replay==pred).mean())
                assert cross[label]>=.99
        w = send(m,ids[:512])
        z = leaf.read(m,w,None)
        send(m,np.zeros_like(ids[:512]))
        np.testing.assert_array_equal(leaf.read(m,w[::-1].copy(),None),z[::-1])
        np.testing.assert_array_equal(leaf.read(m,np.roll(w,256,0),None),np.roll(z,256,0))
    boundaries()
    counts = dict(prior=5,membership=N,archive=N,cross=4096,isolation=3,decision=5)
    meta.update(replayed=True,cross=cross,observations=observations(SPEC,{k:(0,v) for k,v in counts.items()}))


def tally(ids,seen,base,y,donor):
    now = y==ids
    exact,prior = now.all(1),(base==ids).all(1)
    result = {}
    for label,ix in [('all',np.ones_like(seen)),('absent',~seen),('present',seen)]:
        result[label] = dict(n=int(ix.sum()),tokens=int(now[ix].sum()),exact=int(exact[ix].sum()),
                             agreement=int((base[ix]==y[ix]).sum()),donor=int((ids[ix]==donor[ix]).sum()),
                             fixed=int((ix&exact&~prior).sum()),damaged=int((ix&~exact&prior).sum()))
    return result,exact[~seen]


def contrasts(hits):
    n = len(hits['Old'])
    sample = np.random.default_rng(3221).integers(n,size=(5000,n),dtype=np.int32)
    summary = {}
    for label in ('Old','Eight'):
        delta = hits['Dual'].astype(np.int8)-hits[label]
        vals = delta[sample].mean(1)
        summary[label] = dict(estimate=float(delta.mean()),ci95=np.quantile(vals,[.025,.975]).tolist())
    return summary


@torch.no_grad()
def main(mode,out,*paths):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    meta,files,ids,wire,base,seen = inputs(*paths)
    models = {k:fit.load_model(v.with_suffix('.pt'),leaf=k=='Old') for k,v in files.items()}
    qualify(meta,files,models,ids,wire,base)
    if mode=='preflight':
        out.mkdir(exist_ok=True,parents=True)
        return write(out/'setup.json',meta)
    assert meta==load(out/'setup.json')
    verify = mode=='verify'
    views,raw,hits = {},{},{}
    for writer,m in models.items():
        payload = wire.copy() if writer=='Old' else send(m,ids)
        packet = dict(wire=payload)
        views[writer] = {}
        for reader,r in models.items():
            y = packet[reader] = leaf.read(r,payload,None)
            donor = packet[reader+'_donor'] = leaf.read(r,np.roll(payload,N//2,0),None)
            np.testing.assert_array_equal(donor,np.roll(y,N//2,0))
            summary,exact = tally(ids,seen,base[0],y,donor)
            views[writer][reader] = summary
            if writer=='Old':
                hits[reader] = exact
            print(writer,reader,summary['absent'])
        raw[writer] = store(out,writer,packet,verify)
    pairs = contrasts(hits)
    status = classify(views['Old']['Dual']['absent'],pairs)
    rec = dict(views=views,raw=raw,contrasts=pairs,setup=digest(out/'setup.json'),decision=status)
    if verify:
        assert rec==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),rec)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    main(sys.argv[1],*map(Path,sys.argv[2:]))
