"""F349. Interpolate continuation votes from a fixed archive with a frozen text reader."""
from pathlib import Path
import sys
import resource
import time
import numpy as np
import torch

import audit325
import keyrate_codec as codec
import resume_panel
import scale_index
import subword_beam as beam
import subword_breadth as features
import subword_indexscale
import subword_recheck
import subword_suffix as reader
import subword_widerate as encode
import test_subword_votes as tests
import vote_lookup as lookup
import vote_probe as probe
from subword_common import HERE,bind,digest,load,observations,stream,write
from subword_countwords import store

SPEC=HERE.parent/'tasks/00337-subword-votes.json'
MODULES=sorted(set(subword_indexscale.MODULES+reader.MODULES)|set(resume_panel.code())|{
    'subword_indexscale','subword_suffix','subword_recheck','vote_lookup','vote_probe',
    'subword_votes','test_subword_votes','audit349','story_corpus'})
INPUTS={
    257:('corpus','3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b'),
    258:('dense','01a94285bab0d4ca75a999bf79d4ecc4a68f366086064fe7dd3fef2bf58b2fa4'),
    263:('recursive','f1ca4a361f5b85e141e7624dada4a8668d67b93a3cfbdc4b2598c742bad6498b'),
    284:('adapt','960d398d9fc7e96e61b790d4f175d6e7acadfaf1bba39105c847cccc0764d330'),
    286:('keyrate','67db2b2fe1821419fa6596a828b55462779c2a63732041bd1e2b36240c637dd4'),
    310:('breadth','c0deb8b9f96152f897c4e33f5ee68a8a55299bac7a0e9aaebf56678fa6a6f5b2'),
    339:('indexscale','f64cf7e1b671ae1a421ef63e719c18d33202971825762243a4d937e94aa639f1'),
    342:('resume','5ce5a14c4ecbfd0f7cc7738d72fa57f008118ae7cfb150e09152c6b94246610d')}
EQ=np.testing.assert_array_equal


def inputs(root):
    p={i:root/f'exp_{i:05d}'/('001_'+name) for i,(name,_) in INPUTS.items()}
    cfg=bind(p[257],SPEC,MODULES)
    r={}
    for i,(_,sha) in INPUTS.items():
        a=p[i]
        assert digest(a/'verified.json')==sha
        cfg['f'+str(i)]=sha
        old=r[i]=load(a/'verified.json')
        assert old==load(a/'scores.json')
        assert digest(a/'setup.json')==(old['training']['setup'] if i==258 else old['setup'])
        source=load(a/'setup.json').get('code',{})
        assert all(source.get(k,h)==h for k,h in cfg['code'].items())
    assert digest(p[258]/'terminal.pt')==r[258]['training']['weights']
    assert digest(p[263]/'Mean.pt')==r[263]['updates']['Mean']['weights']
    assert digest(p[284]/'Synopsis.pt')==r[284]['training']['Synopsis']['weights']
    for i,k in [(310,'Synopsis'),(339,'messages'),(339,'Grouped98304'),(342,'results-Suffix')]:
        assert digest(p[i]/(k+'.npz'))==r[i]['raw'][k]
    assert digest(p[342]/'source.json')==load(p[342]/'setup.json')['source']
    panel=load(p[342]/'source.json')
    for k,ext in [('panel','.npz'),('rows','.json')]:
        assert digest(p[342]/(k+ext))==panel[k]
    data=dict(np.load(p[342]/'panel.npz'))
    meta,_,book,refq,*_=beam.inputs(root)
    assert meta['f286']==cfg['f286']
    for n in (328,331):
        k='f'+str(n)
        assert meta[k]==load(p[339]/'setup.json')[k]
        cfg[k]=meta[k]
    buf=stream(p[257],'report')[:98304*16+1].copy()
    records=buf[:-1].reshape(-1,16)
    values=buf[16::16].copy()
    EQ(values[:-1],records[1:,0])
    assert values.shape==(98304,)
    center=np.load(p[310]/'Synopsis.npz')['center']
    source=np.load(p[339]/'messages.npz')['codes']
    with np.load(p[339]/'Grouped98304.npz') as z:
        index=(z['layout'],z['summary'])
        path,selected=scale_index.query(refq,index,16)
        EQ(path,z['visits16'])
        EQ(selected,z['leaves16'])
        EQ(beam.use(book,source,selected,refq),z['scores16'])
    return cfg,p,records,values,data,center,source,book,index


def distinct(p,records,values,panel):
    rows=load(p[342]/'rows.json')
    docs={row['doc'] for row in rows}
    assert all(x['shard']=='data41.json' for x in rows) and len(docs)==8704
    assert not audit325.overlap_doc(('data49.json',
        '0605d3ca8b276323a4819df54e17c5f4f20c832c4426536edc473f023a946ae2',docs))
    original=np.r_[records.ravel(),values[-1]]
    queries=panel['windows'][:,64:160]
    assert queries.shape==(8704,96) and len(set(map(bytes,queries)))==8704
    assert not subword_recheck.corpus_matches(original,dict(q=queries),
                                              np.bincount(original,minlength=10000))['q'].any()
    EQ(np.sort(panel['arrival'].ravel()),np.arange(8704))
    for actual,expected in zip((panel['arrival'],panel['trials']),resume_panel.assignment()):
        EQ(actual,expected)


def sent(models,x):
    tree,head=models
    return np.vstack([features.projection(head,features.reader.send(tree,x[i:i+3072],16)[0])
                      for i in range(0,len(x),3072)])


def centered(raw,center):
    return codec.normalize(codec.values(raw)-center)


def packed(x,book):
    return np.vstack([encode.encode(x[i:i+3072],48,None,book) for i in range(0,len(x),3072)])


def forecast(lm,windows):
    with torch.cuda.device(1):
        return reader.story(lm,windows[:,64:160],windows[:,160:])


def reference(lm,models,p,windows,pilot):
    observed=lookup.observed(windows)
    wire=sent(models,observed)
    result=forecast(lm,windows)
    if pilot:
        ref=load(p[342]/'setup.json')['pilot']['suffix']
        assert abs(float(result['cost'].mean())-ref)<1e-11
        # Match complete projection batches in both passes. A short final GEMM can round differently.
        altered=windows.copy()
        altered[:,161:]=(altered[:,161:]+1)%10000
        alt=forecast(lm,altered)
        EQ(alt['cost'][:,0],result['cost'][:,0])
        assert not np.array_equal(alt['cost'][:,1:],result['cost'][:,1:])
        alternate=sent(models,lookup.observed(altered))
        EQ(alternate[::4],wire[::4])
        assert not np.array_equal(alternate[1::4],wire[1::4])
    else:
        with np.load(p[342]/'results-Suffix.npz') as saved:
            EQ(result['pred'],saved['pred'])
            np.testing.assert_allclose(result['cost'],saved['cost'],atol=1e-10,rtol=0)
    return dict(**result,wire=wire,observed=observed,targets=windows[:,lookup.OFFSETS].reshape(-1))


def qualify(values,source,book,bank):
    _,first=np.unique(source,axis=0,return_index=True)
    ids=np.sort(first)[:32]
    for x in (bank,codec.read(source,book)[0]):
        picked=lookup.exact(x[ids],x)
        EQ(picked[:,0],ids)
        truth=values[ids]
        assert ((values[picked]==truth[:,None]).sum(1)>0).all()
        # Shift only the first neighbor's value. Other votes stay fixed.
        labels=values[picked]
        count=(labels==truth[:,None]).sum(1)
        labels[:,0]=(labels[:,0]+1)%10000
        EQ((labels==truth[:,None]).sum(1),count-1)
    for fn in (tests.suffix,tests.ties,tests.causal,tests.interpolation,tests.decision):
        fn()
    return observations(SPEC,{k:(0,n) for k,n in dict(archives=len(INPUTS),records=98304,
        distinct=8704,reader=512,neighbors=32,reference=768,causal=512,pilots=2048,controls=5).items()})


@torch.no_grad()
def main(mode,out,root):
    pre,replay=mode=='preflight',mode=='verify'
    torch.set_float32_matmul_precision('highest')
    for device in (0,1):
        torch.cuda.set_per_process_memory_fraction(.25,device)
    out.mkdir(exist_ok=True,parents=True)
    cfg,p,records,values,panel,center,source,book,index=inputs(root)
    if pre:
        distinct(p,records,values,panel)
    saved=None if pre else load(out/'setup.json')
    _,trial,windows=resume_panel.split(panel,pre)
    assert windows.shape==((512 if pre else 8192),192)
    cfg['reader_device']=torch.cuda.get_device_name(1)
    assert '3090' in cfg['device'] and '4090' in cfg['reader_device']
    with torch.cuda.device(1):
        lm=features.reader.reader('Dense',p[258],None,None).requires_grad_(False)
    models=features.endpoint('Synopsis',p[263],p[284],None,None)
    cfg['frozen']=reader.old.frozen((lm,*models))
    assert cfg['frozen'][0]==load(p[342]/'setup.json')['frozen'][0]
    if not pre:
        assert cfg=={k:v for k,v in saved.items() if k not in ('bank','pilot','choices','observations')}
        assert saved['pilot']==digest(out/'pilot.npz')
        assert saved['bank']==digest(out/'store.npz')
        assert not any(x['value'] for x in saved['observations'])
    tic=time.monotonic()
    bankwire=sent(models,records)
    raw=reference(lm,models,p,windows,pre)
    assert cfg['frozen']==reader.old.frozen((lm,*models))
    elapsed=dict(inference=time.monotonic()-tic,peak_cuda=[torch.cuda.max_memory_allocated(i) for i in (0,1)])
    del lm,models
    for device in (0,1):
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    print('Frozen keys and reader checks passed.',elapsed,flush=True)
    tic=time.monotonic()
    bank=centered(bankwire,center)
    EQ(packed(bank,book),source)
    q=centered(raw['wire'],center)
    raw['query']=packet=packed(q,book)
    raw.update(lookup.literal(raw['observed'],records))
    elapsed['keys_and_literal']=time.monotonic()-tic
    if pre:
        cfg['observations']=qualify(values,source,book,bank)
    print('All F339 keys matched.',elapsed['keys_and_literal'],flush=True)
    tic=time.monotonic()
    raw['Float']=lookup.exact(q,bank)
    del bank,q
    elapsed['Float']=time.monotonic()-tic
    print('Float full scan seconds',elapsed['Float'])
    query=codec.read(packet,book)[0]
    tic=time.monotonic()
    raw['Packed']=lookup.exact(query,codec.read(source,book)[0])
    elapsed['Packed']=time.monotonic()-tic
    print('Packed full scan seconds',elapsed['Packed'])
    tic=time.monotonic()
    raw.update(lookup.beam(query,source,book,index))
    elapsed['Beam']=time.monotonic()-tic
    raw.update(lookup.votes(raw,values,raw['targets']))
    raw['quartets']=trial//4
    costs=raw['cost'][:,::8].reshape(-1)
    if pre:
        cfg['choices']=probe.pilot(costs,raw)
        cfg['bank']=store(out,'store',dict(wire=bankwire,values=values),False)[0]
        cfg['pilot']=store(out,'pilot',raw,False)[0]
        print('Pilot',cfg['choices'])
        return write(out/'setup.json',cfg)
    assert store(out,'store',dict(wire=bankwire,values=values),True)[0]==saved['bank']
    weights=saved['choices']['weights']
    result=dict(setup=digest(out/'setup.json'),raw=store(out,'report',raw,replay)[0],
                **probe.evaluate(costs,raw,weights,raw['quartets']))
    elapsed['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if replay:
        assert result==load(out/'scores.json')
    write(out/('replay-time.json' if replay else 'time.json'),elapsed)
    write(out/('verified.json' if replay else 'scores.json'),result)
    print(result['decision'],result['selected']['arms']['Packed'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
