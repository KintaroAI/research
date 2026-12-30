"""F339. Search five prefixes of one continuously encoded, open passage stream."""
from pathlib import Path
import sys
import time
import resource
import numpy as np
import torch

import subword_beam as beam
import scale_index as index
import scale_probe as probe
import subword_breadth as frozen
import subword_widerate as wide
from subword_countwords import store
from subword_common import HERE,bind,load,digest,write,observations,stream

SPEC=HERE.parent/'tasks/00327-subword-indexscale.json'
MODULES=sorted(set(frozen.MODULES+list(beam.MODULES)+['subword_beam','subword_indexscale',
        'scale_index','scale_probe','subword_widerate','test_subword_indexscale','audit339','audit327']))


def inputs(root):
    p={i:root/f'exp_{i:05d}'/('001_'+s) for i,s in [(257,'corpus'),(263,'recursive'),(284,'adapt'),
         (310,'breadth'),(331,'neighborhood'),(336,'beam')]}
    cfg=bind(p[257],SPEC,MODULES)
    assert '3090' in cfg['device']
    ref,packet,book,x,sides,labels,truth,d=beam.inputs(root)
    for n in (286,328,331):cfg[f'f{n}']=ref[f'f{n}']
    for i in (263,284,310,336):
        r=load(p[i]/'verified.json')
        assert r==load(p[i]/'scores.json') and r['setup']==digest(p[i]/'setup.json')
        cfg[f'f{i}']=digest(p[i]/'verified.json')
        if i==336:
            assert r['decision']=='success' and load(p[i]/'setup.json')['f331']==cfg['f331']
            for k,v in r['raw'].items():assert digest(p[i]/(k+'.npz'))==v
        if i==310:assert digest(p[i]/'Synopsis.npz')==r['raw']['Synopsis']
        if i==284:assert digest(p[i]/'Synopsis.pt')==r['training']['Synopsis']['weights']
        if i==263:assert digest(p[i]/'Mean.pt')==r['updates']['Mean']['weights']
    assert load(p[331]/'setup.json')['f310']==cfg['f310']
    a=stream(p[257],'report')[:16*index.SIZES[-1]].reshape(-1,16)
    assert a.shape==(98304,16)
    query=d['ids'].reshape(-1,16)
    assert set(map(tuple,query)).isdisjoint(map(tuple,a))
    return cfg,p,packet,book,x,sides,labels,d,a,query


@torch.no_grad()
def encode(data,p,book):
    model,head=frozen.endpoint('Synopsis',p[263],p[284],None,None)
    center=np.load(p[310]/'Synopsis.npz')['center']
    rows=[]
    for i in range(0,len(data),3072):
        message=frozen.projection(head,frozen.reader.send(model,data[i:i+3072],16)[0])
        keys=beam.codec.normalize(beam.codec.values(message)-center)
        rows.append(wide.encode(keys,48,None,book))
    return np.vstack(rows)


def qualify(p,packet,book,x,sides,q,early):
    beam.check_case()
    probe.controls()
    np.testing.assert_array_equal(encode(q,p,book),packet)
    keys=beam.codec.read(early,book)[0]
    assert np.unique(early,axis=0).shape[0]>=300
    assert np.allclose(np.linalg.norm(keys,axis=1),1.,atol=.001)
    for vec in (x,keys):
        sim=vec@vec.T
        assert np.all(sim.max(1)-sim.diagonal()<1e-9)
    for j in (0,1):
        dst,src=sides[j],sides[1-j]
        for kind in index.KINDS:
            saved=np.load(p[336]/(kind+str(j)+'.npz'))
            topology=index.construct(x[dst],kind)
            np.testing.assert_array_equal(topology[0],saved['leaves'])
            np.testing.assert_array_equal(topology[1],saved['summary'])
            path,sel=index.query(x[src],topology,8)
            np.testing.assert_array_equal(path,saved['visits8'])
            np.testing.assert_array_equal(sel,saved[kind+'8'])
            _,all_ids=index.query(x, index.construct(keys,kind),128)
            np.testing.assert_array_equal(all_ids.copy().shape,(768,384))
            np.testing.assert_array_equal(np.sort(all_ids,axis=1),np.tile(np.arange(384),(768,1)))
            np.testing.assert_allclose(beam.use(book,early,all_ids,x),
                 np.take_along_axis(x@keys.T,all_ids,axis=1),atol=1e-12)
    for n in index.SIZES:
        for b in index.WIDTHS:
            depth=index.height(n)
            expected=sum(min(1<<level,2*b) for level in range(1,depth+1))
            assert index.cost(n,b)==(expected,3*b)
    tests=dict(data=98304,reference=768,active=384,full=768,separated=384,paths=768,budget=30,verdict=5)
    return observations(SPEC,{k:(0,v) for k,v in tests.items()})


def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    cfg,p,packet,book,q,sides,labels,d,a,query=inputs(root)
    out.mkdir(exist_ok=True,parents=True)
    early=encode(a[:384],p,book)
    if mode=='preflight':
        cfg['observations']=qualify(p,packet,book,q,sides,query,early)
        print('Candidate sample distinct',len(np.unique(early,axis=0)))
        return write(out/'setup.json',cfg)
    ref=load(out/'setup.json')
    assert ref.pop('observations') and ref==cfg
    replay=mode=='verify'
    tic=time.monotonic
    start=tic()
    codes=encode(a,p,book)
    np.testing.assert_array_equal(codes[:384],early)
    raw=dict(messages=store(out,'messages',dict(codes=codes),replay)[0])
    bank=beam.codec.read(codes,book)[0]
    masks=probe.word_masks(a,d['markers'])
    times=dict(encoding=tic()-start)
    views={}
    primary={}
    for n in index.SIZES:
        start=tic()
        cut=probe.truth(q,bank[:n])
        stats=times[str(n)]=dict(reference=tic()-start)
        row=views[str(n)]=dict(unique=len(np.unique(codes[:n],axis=0)))
        for k in index.KINDS:
            start=tic()
            layout,summary=idx=index.construct(bank[:n],k)
            summary_time=tic()-start
            stats[k]=dict(build=summary_time)
            fields=dict(layout=layout,summary=summary,cut=cut)
            row[k]=dict(bytes=layout.nbytes+summary.nbytes+codes[:n].nbytes)
            for b in index.WIDTHS:
                u=str(b)
                start=tic()
                path,found=index.query(q,idx,b)
                sim=beam.use(book,codes[:n],found,q)
                stats[k][u]=tic()-start
                metrics=probe.scores(labels,masks,found,sim,cut)
                row[k][u]=probe.report(metrics)
                if n==98304 and b==16:primary[k]=metrics[:,0]
                fields['visits'+u],fields['leaves'+u],fields['scores'+u]=path,found,sim
            key=k+str(n)
            raw[key]=store(out,key,fields,replay)[0]
            print(key,[round(row[k][str(b)]['estimate'],4) for b in index.WIDTHS],
                  'seconds',round(summary_time,2),flush=True)
    verdict=probe.judge(primary['Grouped'],primary['Order'],sum(index.cost(98304,16))/98304)
    r=dict(setup=digest(out/'setup.json'),raw=raw,views=views,**verdict)
    if replay:assert r==load(out/'scores.json')
    times['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write(out/('replay-time.json' if replay else 'time.json'),times)
    write(out/('verified.json' if replay else 'scores.json'),r)
    print(r['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
