"""F338. Hold F336's membership fixed and replace the internal messages."""
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load
from subword_countwords import store
from subword_holdout import write
import beam_index
import keyrate_codec
import subword_beam as base
import tinyindex_probe as probe
import tinyindex_wire as wire
import widerate_data
import test_subword_tinyindex as tests

HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00326-subword-tinyindex.json'
FILES=sorted(set(base.MODULES+('subword_tinyindex','tinyindex_wire','tinyindex_probe',
                               'test_subword_tinyindex','audit338')))
BINDINGS={
    286:'67db2b2fe1821419fa6596a828b55462779c2a63732041bd1e2b36240c637dd4',
    328:'f10ae44694412cf0efba0ba56e3ca483a6e5a0ed8a15a102bfc7992ca8975564',
    331:'8c08dacc728382a8ff045e06090d9b7e7e5707801dce9b17b104d0f8f74547e7',
    336:'1e9e0b05f560bf77a9eb6a5c4775a0d3c0da8f79cf7a3957514846ac0b0cb36c'}


def equal(x,y):
    np.testing.assert_array_equal(x,y,strict=True)


def close(x,y):
    np.testing.assert_allclose(x,y,atol=1e-12,rtol=0,equal_nan=False)


def inputs(root):
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    original,packet,table,x,sides,labels,truth,d=base.inputs(root)
    p=root/'exp_00336/001_beam'
    old=load(p/'setup.json')
    assert old.pop('observations') and old==original
    assert digest(p/'verified.json')==BINDINGS[336]
    ref=load(p/'verified.json')
    assert ref==load(p/'scores.json') and ref['decision']=='success'
    assert ref['setup']==digest(p/'setup.json')
    for name,h in ref['raw'].items():
        assert digest(p/(name+'.npz'))==h
    cfg=dict(spec_sha256=digest(SPEC),code={name:digest(HERE/(name+'.py')) for name in FILES},
             numpy=np.__version__,f336=BINDINGS[336])
    for n in (286,328,331):
        key=f'f{n}'
        assert original[key]==BINDINGS[n]
        cfg[key]=BINDINGS[n]
    a=root/'exp_00286/001_keyrate'
    archive=load(a/'verified.json')['raw']
    for name in ['Gaussian.f32']+[widerate_data.dictionary('Synopsis',b) for b in wire.RATES]:
        assert digest(a/name)==archive[name]
    projection=widerate_data.projection(a)
    equal(projection,keyrate_codec.projection())
    books={b:widerate_data.book(a,'Synopsis',b) for b in wire.RATES}
    equal(books[48],table)
    markers=d['ids'].reshape(768,16)[np.arange(768),d['pos'].ravel()]
    equal(markers.astype('i8'),d['markers'].ravel()[labels])
    assert all(np.all(np.bincount(labels[side])==12) for side in sides)
    return cfg,p,packet,x,sides,labels,truth,books,projection,ref


def write_message(path,values,pre,files):
    """No container data, padding or latent floating-point arrays on the wire."""
    if pre:
        with path.open('xb') as f:
            values.tofile(f)
    loaded=np.fromfile(path,dtype=values.dtype).reshape(values.shape)
    equal(values,loaded)
    assert path.stat().st_size==values.nbytes
    files[path.name]=digest(path)
    return loaded


def prepare(out,root,pre):
    cfg,p,packet,x,sides,labels,truth,books,projection,ref=inputs(root)
    files={}
    scans=[]
    banks=[]
    # Each query comes from the other candidate bank. Persist both 48-byte message banks.
    leaf=[write_message(out/f'leaves{j}.bin',packet[indices],pre,files)
          for j,indices in enumerate(sides)]
    for j,dst in enumerate(sides):
        src=sides[1-j]
        messages={}
        for arm in ('Grouped','Miswired'):
            with np.load(p/f'{arm}{j}.npz') as z:
                equal(z['dst'],dst)
                equal(z['src'],src)
                layout,summary=beam_index.index(x[dst],arm,j)
                equal(z['leaves'],layout)
                equal(z['summary'],summary)
            if arm=='Grouped':
                slots=write_message(out/f'order{j}.i16',layout,pre,files)
            else:
                equal(layout,slots)
            for kind in (wire.ALL if arm=='Grouped' else wire.DAMAGED):
                tag=kind if arm=='Grouped' else 'Wrong'+kind
                raw=wire.write(kind,summary,books,projection)
                assert raw.shape==(254,wire.size(kind)) and raw.dtype==np.uint8
                messages[tag]=write_message(out/f'{tag}{j}.bin',raw,pre,files)
        dst_packet=leaf[j]
        src_packet=leaf[1-j]
        direct=x[src]@x[dst].T
        plain_ids=np.tile(np.arange(384),(384,1))
        flat,baseline=probe.score(direct,plain_ids,labels[dst],labels[src])
        close(baseline,truth[src])
        counts=wire.occupied(dst_packet)
        all_ids=write_message(out/f'occupied{j}.u16',np.concatenate(counts),pre,files)
        offsets=write_message(out/f'offsets{j}.u16',np.cumsum([0]+list(map(len,counts))).astype('<u2'),pre,files)
        active=[all_ids[a:b] for a,b in zip(offsets[:-1],offsets[1:],strict=True)]
        for entries in (None,active):
            sim=wire.scan(src_packet,dst_packet,books[48],entries)
            close(sim,direct)
            prob,rate=probe.score(sim,plain_ids,labels[dst],labels[src])
            close(prob,flat)
            close(rate,truth[src])
        scans.append(dict(dense=probe.scan_cost(32*4096,False),occupied=probe.scan_cost(len(all_ids),True),
                          offsets=offsets.nbytes,active=[len(v) for v in active]))
        banks.append((src,dst,src_packet,dst_packet,slots,messages,direct,flat))
        print('Bank',j,'occupied entries',len(all_ids))
    cfg.update(files=files,scans=scans)
    return cfg,p,banks,books,projection,labels,truth,ref


def verify_path(packet,ids,visits,b):
    budget=probe.cost(packet,b)
    assert visits.shape==(384,budget['internal']) and ids.shape==(384,budget['leaf'])
    assert np.all(np.diff(np.sort(ids,axis=1))>0)
    assert np.all(np.diff(np.sort(visits,axis=1))>0)


def run_paths(mode,out,p,banks,books,projection,labels,truth,ref):
    pre=mode=='preflight'
    raw={}
    records={b:{} for b in wire.BEAMS}
    for j,(src,dst,src_packet,dst_packet,slots,messages,direct,flat) in enumerate(banks):
        for tag,message in messages.items():
            kind=tag.removeprefix('Wrong')
            if pre and kind!=tag:
                continue
            beams=(8,128) if pre and tag=='Half' else (128,) if pre else (8,) if kind!=tag else wire.BEAMS
            payload={}
            for b in beams:
                visits,ids,sim=wire.route(kind,message,src_packet,slots,dst_packet,books,projection,b)
                verify_path(kind,ids,visits,b)
                close(sim,np.take_along_axis(direct,ids,axis=1))
                if tag=='Half':
                    with np.load(p/f'Grouped{j}.npz') as z:
                        equal(visits,z['visits'+str(b)])
                        equal(ids,z['Grouped'+str(b)])
                        close(sim,z['Groupedsim'+str(b)])
                result=probe.score(sim,ids,labels[dst],labels[src],flat)
                if b==128:
                    close(result[:,0],1.)
                    close(result[:,1],truth[src])
                records[b].setdefault(tag,np.full((768,2),np.nan))[src]=result
                payload['visits'+str(b)]=visits
                payload['ids'+str(b)]=ids
                payload['sim'+str(b)]=sim
            if not pre:
                raw[tag+str(j)],_=store(out,tag+str(j),payload,mode=='verify')
        if not pre:
            for name,which in (('Order','Order'),('Random','SameCost')):
                with np.load(p/f'{name}{j}.npz') as z:
                    ids=z[which+'8']
                    sim=z[which+'sim8']
                    assert ids.shape==(384,24 if name=='Order' else 102)
                    close(sim,np.take_along_axis(direct,ids,axis=1))
                records[8].setdefault(name,np.full((768,2),np.nan))[src]=probe.score(
                    sim,ids,labels[dst],labels[src],flat)
    for b in (8,128) if pre else wire.BEAMS:
        assert all(np.isfinite(arr).all() for arr in records[b].values())
        assert probe.summary(records[b]['Half'])==ref['views'][str(b)]['Grouped']
        if not pre:
            print('Width',b,{t:np.round(a.mean(0),4).tolist() for t,a in records[b].items()})
    if not pre:
        for term,label in (('Order','Order'),('Random','SameCost')):
            assert probe.summary(records[8][term])==ref['views']['8'][label]
    return raw,records


def observations():
    known=dict(archives=4,layout=768,replay=768,bits=tests.packing(),damaged=tests.poison(),
               exhaustive=7680,lookup=384*768,gates=tests.checks())
    spec=load(SPEC)
    all_items=spec['input']+spec['control']+spec['measurement']
    assert set(known)=={item['group'] for item in all_items}
    for item in all_items:
        assert item['metric']=='errors' and item['limit']==0 and item['op']=='=='
        assert known[item['group']]>=item['min_count']
    return [dict(group=k,count=n,metric='errors',value=0) for k,n in known.items()]


def main(mode,out,root):
    assert mode in ('preflight','run','verify')
    out.mkdir(exist_ok=True,parents=True)
    pre=mode=='preflight'
    cfg,*args=prepare(out,root,pre)
    cfg['observations']=observations()
    if not pre:
        assert cfg==load(out/'setup.json')
    raw,rows=run_paths(mode,out,*args)
    if pre:
        print('Qualified',cfg['observations'])
        return write(out/'setup.json',cfg)
    r=dict(setup=digest(out/'setup.json'),raw=raw,flat=args[-1]['flat'],
           **probe.benchmark(rows,cfg['scans']))
    print(r['decision'],r['winner'])
    if mode=='run':
        return write(out/'scores.json',r)
    assert load(out/'scores.json')==r
    write(out/'verified.json',r)


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
