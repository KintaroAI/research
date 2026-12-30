"""F341. Search immutable runs before and after the largest replacement cascade."""
from pathlib import Path
import resource
import sys
import time
import numpy as np

import forest_runs as runs
import forest_probe as probe
import subword_beam as base
import test_subword_forest as checks
from audit257 import load,digest
from subword_countwords import store
from subword_holdout import write


HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00329-subword-forest.json'
MODULES=set(base.MODULES+('scale_index','scale_probe','tinyindex_wire','audit339','forest_runs',
                         'forest_probe','test_subword_forest','subword_forest','audit341'))
ARCHIVES={
    257:('corpus','3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b'),
    286:('keyrate','67db2b2fe1821419fa6596a828b55462779c2a63732041bd1e2b36240c637dd4'),
    328:('fresh','f10ae44694412cf0efba0ba56e3ca483a6e5a0ed8a15a102bfc7992ca8975564'),
    331:('neighborhood','8c08dacc728382a8ff045e06090d9b7e7e5707801dce9b17b104d0f8f74547e7'),
    338:('tinyindex','f1832d37165a3317fb1d443daf5afcc23f01436a05a66c9a36faa34e05fc09cc'),
    339:('indexscale','f64cf7e1b671ae1a421ef63e719c18d33202971825762243a4d937e94aa639f1')}


def inputs(root):
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg=dict(spec_sha256=digest(SPEC),code={k:digest(HERE/(k+'.py')) for k in MODULES},numpy=np.__version__)
    paths={}
    for n,(suffix,h) in ARCHIVES.items():
        a=paths[n]=root/f'exp_{n:05d}'/('001_'+suffix)
        assert digest(a/'verified.json')==h
        cfg['f'+str(n)]=h
        if n>=338:
            r,c=load(a/'verified.json'),load(a/'setup.json')
            assert digest(a/'setup.json')==r['setup'] and r==load(a/'scores.json')
            for key,value in cfg['code'].items():
                assert c['code'].get(key,value)==value
            for m in (286,328,331):
                assert c['f'+str(m)]==cfg['f'+str(m)]
    src=paths[339]
    assert r['decision']=='success'
    for name in ('messages','Order384','Grouped384','Order98304','Grouped98304'):
        assert digest(src/(name+'.npz'))==r['raw'][name]
    words=paths[257]/'report.bin'
    assert digest(words)==load(paths[257]/'verified.json')['splits']['report']['sha']
    meta,packet,book,q,_,labels,_,d=base.inputs(root)
    for n in (286,328,331):
        assert cfg['f'+str(n)]==meta['f'+str(n)]
    assert q.shape==(768,512) and packet.shape==(768,48)
    data=np.memmap(words,mode='r',dtype='<u2',shape=(98304,16))
    codes=runs.freeze(np.load(src/'messages.npz')['codes'])
    assert codes.shape==(98304,48) and codes.dtype==np.uint8
    masks=probe.scale_probe.word_masks(data,d['markers'])
    cfg.update(packets=runs.stamp(codes),queries=runs.stamp(packet),book=runs.stamp(book))
    return cfg,src,r['views'],codes,book,q,labels,masks


def references(src,archived,codes,book,q,labels,masks,pre):
    """Replay frozen reference paths and exact scores. No oracle passed into search."""
    bank=base.codec.read(codes,book)[0]
    assert np.isfinite(bank).all()
    cut,mass=probe.exact(q,bank)
    primary={}
    views={}
    for n in ((384,98304) if pre else (98304,)):
        v=archived[str(n)]
        assert v['unique']==len(np.unique(codes[:n],axis=0))
        ref=cut if n==98304 else probe.scale_probe.truth(q,bank[:384])
        for kind in ('Order','Grouped'):
            rows=views[kind]={}
            with np.load(src/(kind+str(n)+'.npz')) as z:
                np.testing.assert_allclose(z['cut'],ref,atol=1e-12,rtol=0)
                idx=z['layout'],z['summary']
                if n==384:
                    for a,b in zip(idx,runs.scale.construct(bank[:n],kind)):
                        np.testing.assert_array_equal(a,b,strict=True)
                for b in ((16,) if pre else runs.WIDTHS):
                    u=str(b)
                    path,sel=runs.scale.query(q,idx,b)
                    sim=base.use(book,codes[:n],sel,q)
                    for name,arr in [('visits',path),('leaves',sel),('scores',sim)]:
                        np.testing.assert_array_equal(arr,z[name+u],strict=True)
                    score,recall=probe.compare(sel,sim,ref,mass,labels,masks)
                    assert all(score[k]==value for k,value in v[kind][u].items())
                    rows[u]=dict(**score,cost=probe.cost((n,),b,1024))
                    if b==16:
                        primary[kind]=recall
    return cut,mass,primary,views


def qualify():
    schedule=checks.schedule()
    assert len(schedule)==511
    n=checks.delayed()
    checks.bounds()
    counts=dict(archives=len(ARCHIVES),packets=98304,oracle=768,prefix=384,
                schedule=256,delayed=2,exhaustive=n,bounds=3)
    return [dict(metric='errors',group=k,count=v,value=0) for k,v in counts.items()]


def measure(tag,snapshot,q,codes,book,out,raw,replay,stats):
    """A query reads only the saved index packets, query and requested leaves."""
    start=time.monotonic()
    sizes=tuple(r.size for r in snapshot)
    slots,packed=runs.flatten(snapshot)
    if tag=='RegroupSigns':
        packed=np.packbits(packed>=0,axis=1,bitorder='little')
    raw[tag]=store(out,tag,dict(sizes=np.array(sizes,'<i8'),slots=slots,packed=packed),replay)[0]
    del slots,packed,snapshot
    with np.load(out/(tag+'.npz')) as z:
        slots,packed=z['slots'],z['packed']
        assert sizes==tuple(z['sizes'])
    stats[tag]=dict(staging=time.monotonic()-start)
    fields={}
    for b in runs.WIDTHS:
        u=str(b)
        start=time.monotonic()
        path,selected=runs.search(q,sizes,slots,packed,b)
        scores=base.use(book,codes,selected,q)
        assert np.isfinite(scores).all()
        stats[tag][u]=time.monotonic()-start
        fields['visits'+u],fields['leaves'+u],fields['scores'+u]=path,selected,scores
    raw[tag+'-paths']=store(out,tag+'-paths',fields,replay)[0]
    return sizes,fields


def main(mode,out,root):
    cfg,src,archive,codes,book,q,labels,masks=inputs(root)
    out.mkdir(exist_ok=True,parents=True)
    pre=mode=='preflight'
    replay=mode=='verify'
    if not pre:
        setup=load(out/'setup.json')
        assert setup.pop('observations')==qualify() and setup==cfg
    start=time.monotonic()
    cut,mass,primary,views=references(src,archive,codes,book,q,labels,masks,pre)
    elapsed=dict(reference=time.monotonic()-start)
    print('F339 query, packet and score checks passed. Mass',mass.tolist())
    if pre:
        cfg['observations']=qualify()
        return write(out/'setup.json',cfg)
    raw,history,publication={},{},{}
    expected=checks.schedule()
    for kind in runs.STRATEGIES:
        pinned,complete,events,times=runs.grow(codes,book,kind,True)
        assert [(v['batch'],v['start'],v['n']) for v in events]==expected
        elapsed[kind+'-build']=times
        history[kind]=events
        publication[kind]=probe.construction(events,kind)
        if kind=='Regroup':
            with np.load(src/'Grouped98304.npz') as z:
                np.testing.assert_array_equal(complete[0].order,z['layout'],strict=True)
                np.testing.assert_array_equal(complete[0].edges,z['summary'],strict=True)
            for a,b in zip(history['Join'],events):
                if not b['parents']:
                    assert a['key']==b['key']
        for tag,snapshot in [(kind,pinned),('Complete'+kind,complete)]+(
                [('RegroupSigns',pinned)] if kind=='Regroup' else []):
            sizes,fields=measure(tag,snapshot,q,codes,book,out,raw,replay,elapsed)
            if tag=='CompleteRegroup':
                with np.load(src/'Grouped98304.npz') as z:
                    for name,arr in fields.items():
                        np.testing.assert_array_equal(arr,z[name],strict=True)
            rows=views[tag]={}
            for b in runs.WIDTHS:
                u=str(b)
                score,recall=probe.compare(fields['leaves'+u],fields['scores'+u],cut,mass,labels,masks)
                rows[u]=dict(**score,cost=probe.cost(sizes,b,64 if tag=='RegroupSigns' else 1024))
                if b==16:
                    primary[tag]=recall
            print(tag,'recall',[(u,round(v['estimate'],5)) for u,v in rows.items()])
        del pinned,complete,snapshot
    assert views['CompleteRegroup']==views['Grouped'] and runs.stamp(codes)==cfg['packets']
    elapsed['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result=dict(setup=digest(out/'setup.json'),history=history,publication=publication,raw=raw,
                mass=mass.tolist(),views=views,**probe.screen(primary,views['Regroup']['16']['cost']['total']))
    if replay:
        assert result==load(out/'scores.json')
    write(out/('replay-time.json' if replay else 'time.json'),elapsed)
    write(out/('verified.json' if replay else 'scores.json'),result)
    print(result['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
