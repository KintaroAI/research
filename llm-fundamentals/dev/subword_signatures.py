"""F334. Frozen signature selection and transfer on the already examined F330 panel."""
from pathlib import Path
import sys

import numpy as np
import tokenizers
import torch

from audit257 import digest,load
from subword_countwords import stamp,store
from subword_holdout import write
import lexicon_model as encoder
import lexicon_eval as packet
import referent_probe as prior
import signature_probe as probe
import subword_filtered as filt
import test_subword_signatures as checks

HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00322-subword-signatures.json'
FILES=('audit257','story_corpus','subword_holdout','subword_categories','subword_filtered',
       'subword_countwords','breadth_probe','lexicon_eval','lexicon_model','referent_probe',
       'signature_probe','subword_signatures','test_subword_signatures','audit334')
SOURCES={
    257:'3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b',
    313:'620fc9ef11d10677dce731a84580920924bd793738cfe0b9efaae11a2a33d508',
    326:'b10f9ef1aba102bc2962079608e22b6e2bd441e5ad76432911b66a6a086a5185',
    330:'b9bca6afbbe9e9e9481b7fd9bfd2cb41280412fe05b565e21a51e55843a2bad2'}


def paths(root):
    return {n:root/f'exp_{n:05d}'/('001_'+name) for n,name in (
        (257,'corpus'),(313,'filtered'),(326,'lexicon'),(330,'referent'))}


def samples(p,archives,meta):
    assert meta[257]['library']==digest(Path(tokenizers.tokenizers.__file__))
    for name in ('pieces.json','tokenizer.json'):
        assert digest(p[257]/name)==meta[257]['artifacts'][name]
    tok=tokenizers.Tokenizer.from_file(str(p[257]/'tokenizer.json'))
    pieces=[bytes.fromhex(x) for x in load(p[257]/'pieces.json')]
    assert digest(p[313]/'panel.npz')==archives[313]['raw']
    assert digest(p[330]/'panel.npz')==meta[330]['panel']
    old,fresh=(filt.read_panel(p[n]/'panel.npz') for n in (313,330))
    assert set(old['doc'].flat).isdisjoint(fresh['doc'].flat)
    for sampler,panel in ((filt.source,old),(prior.sampler(),fresh)):
        words,pos=sampler.schedule()
        vocab,neutral=sampler.vocabulary(tok,pieces)
        np.testing.assert_array_equal(words,panel['word'])
        np.testing.assert_array_equal(pos,panel['pos'])
        np.testing.assert_array_equal(vocab,panel['markers'])
        target=np.take_along_axis(panel['ids'],pos[...,None],axis=-1)[...,0]
        assert np.array_equal(target,vocab[np.arange(8),words]) and panel['neutral']==neutral
    edits=prior.edits(fresh,old['markers'])
    assert stamp(edits)==meta[330]['edits']
    roles=np.full(10000,-1,dtype='i4')
    roles[np.r_[fresh['markers'],old['markers']]]=np.tile(np.arange(8),2)[:,None]
    roles[neutral]=20
    actual=roles[edits[:,np.arange(768),fresh['pos'].ravel()]]
    positives=np.tile(np.arange(32)//4,2)
    assert (actual[0]==probe.LABELS).all() and (actual[1]==20).all()
    assert (actual[2:]==positives[:,None]).all()
    oracle=checks.oracle(checks.known(actual),old['word'].ravel())
    return old,edits,oracle


def replay(name,p,archives,meta,old,edits):
    for n,k in ((326,name),(326,name+'-weights'),(330,name)):
        assert digest(p[n]/(k+'.npz'))==archives[n]['raw'][k]
    with np.load(p[326]/(name+'-weights.npz')) as weights:
        net=encoder.Code(weights['idf'])
        net.load_state_dict({k:torch.from_numpy(x) for k,x in weights.items()})
        net.eval().requires_grad_(False)
    score=net.emit(old['ids'])
    with np.load(p[326]/(name+'.npz')) as z:
        support=z['wire16'][0]
    np.testing.assert_array_equal(packet.write_scores(score),support,strict=True)
    support=packet.binary(packet.read(support)).reshape(768,512)
    with np.load(p[330]/(name+'.npz')) as z:
        wire=z['wire']
    continuous=np.stack([net.emit(batch) for batch in edits])
    assert wire.shape==(66,768,18)
    for view,reference in zip(continuous,wire,strict=True):
        np.testing.assert_array_equal(packet.write_scores(view),reference,strict=True)
    binary=packet.binary(packet.read(wire))
    assert np.array_equal(binary[0].sum(-1),np.full(768,16))
    orders=probe.select(support,old['word'].ravel())
    single=orders['P'][:,0]
    assert single.tolist()==meta[330]['selected'][name]
    baseline=prior.measure(binary,single)
    assert baseline==archives[330]['views'][name]
    return (support,binary),(score.reshape(768,512),continuous),orders,baseline


def inputs(root):
    encoder.setup()
    p=paths(root)
    spec=load(SPEC)
    assert digest(SPEC.with_suffix('.md'))==spec['plan_sha256']
    code={name:digest(HERE/(name+'.py')) for name in FILES}
    cfg=dict(spec_sha256=digest(SPEC),code=code,numpy=np.__version__,torch=str(torch.__version__),
             threads=torch.get_num_threads(),sizes=list(probe.SIZES),selected={})
    archives,meta={},{}
    for n,expected in SOURCES.items():
        assert digest(p[n]/'verified.json')==expected
        archives[n],meta[n]=load(p[n]/'verified.json'),load(p[n]/'setup.json')
        assert archives[n]==load(p[n]/'scores.json') and archives[n]['setup']==digest(p[n]/'setup.json')
        cfg['f'+str(n)]=expected
        for k,h in code.items():
            if k in meta[n]['code']:
                assert meta[n]['code'][k]==h
        for i,h in SOURCES.items():
            if f'f{i}' in meta[n]:
                assert meta[n][f'f{i}']==h
    old,edits,observed=samples(p,archives,meta)
    data={}
    for name in encoder.ARMS:
        data[name]=replay(name,p,archives,meta,old,edits)
        cfg['selected'][name]={k:x.tolist() for k,x in data[name][2].items()}
        print('Replayed',name,'F313 and F330 packets and F330 intervention controls')
    observed.update(archives=4,support=2304,edits=49920,packets=152064,
                    baseline=len(data),labels=64,rules=checks.rules())
    items=spec['input']+spec['measurement']+spec['control']
    assert {v['group'] for v in items}==set(observed)
    for item in items:
        assert item['metric']=='errors' and item['limit']==0 and item['op']=='=='
        assert observed[item['group']]>=item['min_count']
    cfg['observations']=[dict(group=k,metric='errors',count=v,value=0) for k,v in observed.items()]
    return cfg,data


def compare(inputs):
    binary,continuous,orders,reference=inputs
    payload={}
    views={}
    for prefix in probe.PREFIXES:
        for n in probe.SIZES:
            name=prefix+str(n)
            views[name]=probe.condition(binary[1],orders[prefix][:,:n])
    # The new implementation must reproduce all F330 decisions on familiar one-ID probes.
    one=views['P1']
    assert one['classification']['natural']==reference['classification']['natural']
    assert one['classification']['neutral']==reference['classification']['neutral']
    for mode in ('fresh','familiar'):
        assert one['classification'][mode]==reference['classification'][mode]
        assert one['activation'][mode]==reference['response'][mode]
    assert [g['transfer'] for g in one['groups']]==[g['transfer'] for g in reference['relevance']]
    assert one['deletion']['intact']==reference['retrieval']['intact']
    for tag,features in (('Binary',binary),('Continuous',continuous)):
        payload[tag]=probe.prototype(*features)
        views[tag]=probe.assess(payload[tag])
    return views,payload


def main(mode,out,root):
    assert mode in ('preflight','run','verify')
    out.mkdir(exist_ok=True,parents=True)
    cfg,data=inputs(root)
    if mode=='preflight':
        print('Qualified',cfg['observations'])
        return write(out/'setup.json',cfg)
    assert cfg==load(out/'setup.json')
    raw,views={},{}
    for name,x in data.items():
        views[name],payload=compare(x)
        raw[name],_=store(out,name,payload,mode=='verify')
        print(name,'classification',[(k,v['classification']['natural']['estimate'])
                                     for k,v in views[name].items()])
    result=dict(setup=digest(out/'setup.json'),views=views,raw=raw,**probe.verdict(views))
    print(result['decision'],result['transfer'],result['use'],result['incremental'])
    if mode=='run':
        return write(out/'scores.json',result)
    assert result==load(out/'scores.json')
    write(out/'verified.json',result)


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
