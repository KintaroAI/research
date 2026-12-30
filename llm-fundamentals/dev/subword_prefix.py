"""F293. Direct summary inputs and explicit reopening of 512 older text positions."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend

import prefix_adapter as adapter
import prefix_probe as probe
import subword_open as base
import subword_pairs as pairs
import subword_trits as trits
from subword_dense import text_scores,sample
from subword_common import HERE,Step,bind,digest,load,observations,stream,vector,fingerprint,write
from subword_consequence import frozen_hash

SPEC = HERE.parent/'tasks/00281-subword-prefix.json'
MODULES = ['prefix_adapter','prefix_probe','subword_prefix','test_subword_prefix','audit293',
           'subword_open','subword_pairs','story_corpus','subword_trits','subword_dense',
           'subword_consequence','adapt_writer','subword_codec','subword_tree','subword_recursion',
           'subword_precision','trit_wire','subword_bits','subword_binary','audit280']


def inputs(f257,f258,f263,f280,f284,cache,f228,f242):
    meta = bind(f257,SPEC,MODULES)
    assert '4090' in meta['device'] and torch.get_float32_matmul_precision()=='highest'
    for i,p in [(258,f258),(263,f263),(280,f280),(284,f284)]:
        r = load(p/'verified.json')
        assert r==load(p/'scores.json') and digest(p/'setup.json')==(r['training']['setup'] if i==258 else r['setup'])
        assert load(p/'setup.json')['f257']==meta['f257']
        meta[f'f{i}'] = digest(p/'verified.json')
        if i==258:
            assert digest(p/'terminal.pt')==r['training']['weights']
            assert digest(p/'rows.json')==r['rows'] and digest(p/'predictions.npz')==r['raw']
        elif i==284:
            assert digest(p/'Synopsis-val.npz')==r['raw']['Synopsis-val']
            assert digest(p/'Synopsis.pt')==r['training']['Synopsis']['weights']
        else:
            key = 'Mean' if i==263 else 'Hybrid'
            assert digest(p/(key+'.npz'))==r['updates'][key]['raw']
            assert digest(p/(key+'.pt'))==r['updates'][key]['weights']
    lm = base.reader('Dense',f258,None,None).requires_grad_(False)
    rows,x = pairs.prepare(f257,cache,f228,f242)
    assert load(f258/'rows.json')==rows and fingerprint(x)==load(f258/'setup.json')['cases']
    contexts,labels,cues = probe.names(rows,x)
    train = stream(f257,'train')
    starts,order,rates = adapter.schedule(len(train))
    meta.update(frozen=frozen_hash(lm),starts=fingerprint(starts),order=fingerprint(order),
                rates=fingerprint(rates),contexts=fingerprint(contexts),labels=fingerprint(labels))
    return meta,lm,(rows,x),(contexts,labels,cues),(starts,order,rates)


def panel(f257,split):
    n = {'validation':128,'report':2048}[split]
    return stream(f257,split)[np.arange(n)[:,None]*960+np.arange(576)].astype('i8')


def gpu(a):
    return torch.as_tensor(a,dtype=torch.long,device='cuda')


def earlier(x):
    return x[:,:512].reshape(-1,64).contiguous()


def matrices(lm,ids,context,answers,model=None,v=None,w=None):
    t = adapter.predict(lm,model,v,ids[:,:-1],ids[:,-32:])
    t['names'] = adapter.predict(lm,model,w,context,answers)
    return t


def preflight(meta,lm,cases,names,f257,f258,f263,f280,f284):
    contexts,labels,cues = names
    expected = np.load(f258/'predictions.npz')
    np.testing.assert_allclose(pairs.evaluate(lm,cases),expected['scores'],rtol=0,atol=1e-5)
    _,y = text_scores(lm,sample(f257,'report',256))
    np.testing.assert_array_equal(y,expected['predictions'])
    context = gpu(contexts.reshape(-1,544))
    answers = gpu(labels.reshape(-1,1,2))
    tail = adapter.predict(lm,None,None,context[:,-32:],answers)
    np.testing.assert_array_equal(tail[:,0],tail[:,1])
    assert not probe.hits(tail).any()
    ok = np.eye(2)[None,:,:]
    for x,w in [(ok,1),(-ok,-1),(0*ok,0)]:
        assert probe.hits(x)[0]==(w==1) and probe.influence(x)[0]==w
    val = gpu(panel(f257,'validation'))
    for name in adapter.ARMS:
        writer = adapter.sender(name,lm,f263,f280,f284)
        for m in writer:
            if m is not None:
                assert not any(p.requires_grad for p in m.parameters())
        if name=='Synopsis':
            ref = np.load(f284/'Synopsis-val.npz')['pwire']
            z = gpu(base.panel(f257,'validation'))
        elif name!='Pool':
            with np.load(f263/'Mean.npz' if name=='Mean' else f280/'Hybrid.npz') as a:
                ref = a['wire3' if name=='Mean' else 'wire']
            z = gpu(base.panel(f257,'report'))
        else:
            z = earlier(val)
            ref = adapter.encode(name,writer,z,False)
        wire = adapter.encode(name,writer,z)
        np.testing.assert_array_equal(wire,ref)
        a = adapter.encode(name,writer,earlier(val))
        cut = val.clone()
        cut[:,352:384] = 0
        b = adapter.encode(name,writer,earlier(cut),False)
        np.testing.assert_array_equal((a!=b).any(1).reshape(-1,8),np.tile(np.arange(8)==5,(len(val),1)))
        assert a.nbytes//len(val)==(768 if name=='Hybrid' else 8192)
        model = adapter.fresh().cuda()
        v = adapter.values(name,a)
        ids = val[:,512:-1]
        with torch.no_grad(),sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            p = adapter.logits(lm,model,v,ids,32)
            x = ids.clone()
            x[:,32:] = 0
            q = adapter.logits(lm,model,v,x,32)
            assert torch.equal(p[:,0],q[:,0]) and not torch.equal(p[:,-1],q[:,-1])
    model = adapter.fresh().cuda()
    before = vector(model)
    idx = torch.arange(128,device='cuda')
    step = Step(model,idx,adapter.objective(lm,v,val[:,512:]))
    assert torch.equal(before,vector(model))
    assert all(not x.any() for s in step.opt.state.values() for x in s.values())
    for rate in [0.,.001]:
        stats = step(idx,torch.tensor(rate,device='cuda'))
        assert torch.isfinite(stats).all() and stats.min()>0
        assert torch.equal(before,vector(model))==(rate==0.)
    assert frozen_hash(lm)==meta['frozen']
    counts = dict(archives=5,names=512,geometry=3,causal=4,oracle=3,tail=512,rate=4,updates=2,gradient=2)
    meta['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})


def restored(name,writer,wire):
    if name=='Hybrid':
        return trits.decode(writer[0],wire)[0].reshape(-1,512)
    assert name=='Mean'
    return base.receive(writer[0],wire,16,3)[1].reshape(-1,512)


def encode_archive(name,writer,text,context):
    w = adapter.encode(name,writer,earlier(text))
    u = adapter.encode(name,writer,earlier(context))
    archive = dict(text=w,names=u)
    if name in ('Mean','Hybrid'):
        archive.update(read=restored(name,writer,w),restored=restored(name,writer,u),
                       original=context[:,:512].cpu().numpy().reshape(-1,2,512).astype('<u2'))
    return archive


def evaluate(lm,model,name,a,text,context,answers,scores):
    v,w = (adapter.values(name,a[k]) for k in ('text','names'))
    def score(x,y):
        return matrices(lm,text[:,512:],context[:,512:],answers,model,x,y)
    scores[name] = score(v,w)
    # In the two cue histories, only the changed packet can differ.
    swap = w.reshape(512,2,8,512).flip(1).reshape_as(w)
    scores[name+'Swap'] = score(v.roll(1024,0),swap)
    np.testing.assert_array_equal(scores[name+'Swap']['names'],scores[name]['names'][:,::-1])
    scores[name+'Reverse'] = score(v.flip(1),w.flip(1))
    scores[name+'Zero'] = score(v*0,w*0)
    assert not probe.hits(scores[name+'Zero']['names']).any()
    if 'read' in a:
        x = torch.cat((gpu(a['read']),text[:,512:]),dim=1)
        y = torch.cat((gpu(a['restored']),context[:,512:]),dim=1)
        scores[name+'Open'] = matrices(lm,x,y,answers)


def main(mode,out,f257,f258,f263,f280,f284,cache,f228,f242):
    assert mode in ('preflight','run','verify')
    meta,lm,cases,names,schedule = inputs(f257,f258,f263,f280,f284,cache,f228,f242)
    if mode=='preflight':
        out.mkdir(exist_ok=True,parents=True)
        preflight(meta,lm,cases,names,f257,f258,f263,f280,f284)
        return write(out/'setup.json',meta)
    verify = mode=='verify'
    setup = load(out/'setup.json')
    assert setup.pop('observations') and setup==meta
    train = stream(f257,'train')
    starts,order,rates = schedule
    x = gpu(train[starts[:,None]+np.arange(576)])
    val,text = (gpu(panel(f257,k)) for k in ('validation','report'))
    contexts,labels,cues = names
    context = gpu(contexts.reshape(-1,544))
    answers = gpu(labels.reshape(-1,1,2))
    raw,training,archive,scores = {},{},{},{}
    inp = dict(context=contexts,labels=labels,cues=cues,starts=starts,text=text.cpu().numpy())
    raw['examples'] = base.store(out,'examples',inp,verify)
    for tag,count in probe.TAILS.items():
        scores[tag] = matrices(lm,text[:,544-count:],context[:,-count:],answers)
        print(tag,scores[tag]['cost'].mean(),int(probe.hits(scores[tag]['names']).sum()))
    for name in adapter.ARMS:
        writer = adapter.sender(name,lm,f263,f280,f284)
        frozen = [frozen_hash(m) for m in writer if m is not None]
        t = time.monotonic()
        wire = adapter.encode(name,writer,earlier(x))
        bank,h = adapter.values(name,wire),fingerprint(wire)
        del wire
        print(name,'cache',round(time.monotonic()-t,1),h)
        v = adapter.values(name,adapter.encode(name,writer,earlier(val)))
        model,record = adapter.train(out,name,lm,(bank,x[:,512:]),(val[:,512:],v),order,rates,verify)
        if verify:
            assert h==record['cache']
        del bank
        training[name] = dict(record,cache=h)
        a = archive[name] = encode_archive(name,writer,text,context)
        raw[name] = base.store(out,name,a,verify)
        evaluate(lm,model,name,a,text,context,answers,scores)
        print(name,scores[name]['cost'].mean(),int(probe.hits(scores[name]['names']).sum()))
        assert frozen==[frozen_hash(m) for m in writer if m is not None]
        del model,writer
    assert frozen_hash(lm)==meta['frozen']
    for k,v in scores.items():
        raw['results-'+k] = base.store(out,'results-'+k,v,verify)
    result = dict(setup=digest(out/'setup.json'),training=training,raw=raw,
                  **probe.summary(scores,inp['text'][:,-32:],archive,cues))
    if verify:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)
    print(result['decision'],result['verdicts'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==11
    main(sys.argv[1],*map(Path,sys.argv[2:]))
