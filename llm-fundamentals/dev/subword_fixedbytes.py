"""F343. Fixed-byte comparisons across saved levels of the two frozen F324 trees."""
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from audit266 import pack_reference
from audit279 import frequent
from subword_codec import restore
from subword_common import HERE,bind,digest,load,observations,stream,write
from subword_depth import BATCH,Deep,read_only,write_tree
from subword_precision import check_inverse,pack,unpack

SPEC = HERE.parent/'tasks/00331-subword-breadth.json'
MODULES = ['subword_tree','subword_codec','subword_depth','subword_precision','subword_recursion',
           'audit259','audit263','audit266','audit279','subword_fixedbytes','audit343','test_subword_fixedbytes']
ARMS = ('Plain','Random')
SPANS = (256,128,64,32,16)
SEED = 3431


def layouts(n):
    assert n in (256,512)
    rows = [(span,span//16) for span in SPANS]
    if n==512:
        rows.extend((span,span//32) for span in SPANS[:-1])
    return rows


def key(n,span,bits):
    return f'{n}_{span}_{bits}'


def level(span):
    assert span in SPANS
    return int(math.log2(span//8))


def source(f257,f266,f324):
    cfg = bind(f257,SPEC,MODULES)
    assert '4090' in cfg['device']
    for n,path in ((266,f266),(324,f324)):
        s,r = load(path/'setup.json'),load(path/'verified.json')
        assert r==load(path/'scores.json') and r['setup']==digest(path/'setup.json')
        assert s['f257']==cfg['f257']
        for k in s['code'].keys() & cfg['code'].keys():
            assert s['code'][k]==cfg['code'][k]
        cfg[f'f{n}'] = digest(path/'verified.json')
    assert cfg['device']==s['device'] and r['decision']!='inconclusive'
    for name in ARMS:
        assert r['training'][name]['steps']==60000 and r['training'][name]['reason']=='complete'
        assert r['training'][name]['weights']==digest(f324/name/'Mean.pt')
        assert r['raw'][name]==digest(f324/(name+'.npz'))
    offsets = np.arange(512)*3072
    assert np.all(np.diff(offsets)>=512)
    ids = stream(f257,'report')[offsets[:,None]+np.arange(512)].astype('i8')
    return cfg,ids,frequent(f257),r


def frozen(folder,name):
    model = Deep()
    model.load_state_dict(torch.load(folder/name/'Mean.pt',map_location='cpu',weights_only=True))
    return model.cuda().eval().requires_grad_(False)


def join(first,following,width):
    """Keep independent packets in passage order. Each half uses 256 original IDs."""
    a = first.reshape(-1,256//width,1024)
    if following is None:
        return a.reshape(-1,1024)
    assert first.shape==following.shape
    b = following.reshape(a.shape)
    return np.stack((a,b),axis=1).reshape(-1,1024)


def serialize(original,n,span,bits,check=False):
    values = restore(original,'cuda')
    wire = pack(values,bits)
    if check:
        if bits==16:
            np.testing.assert_array_equal(wire,original)
            assert torch.equal(unpack(wire,bits,'cuda'),values)
        else:
            np.testing.assert_array_equal(wire,pack_reference(original.view('<f2'),bits))
            check_inverse(wire,bits,unpack(wire,bits,'cuda'))
    return wire.reshape(-1,(n//span)*64*bits)


@torch.no_grad()
def decode(model,wire,n,span,bits,targets=None,alternate=False):
    assert len(wire)%BATCH==0 and wire.shape[1]==n//span*bits*64 and wire.dtype==np.uint8
    # Keep the F324 matrix shapes on the GPU. Doubling a batch for 512 IDs
    # changed some BF16 reduction orders and the resulting FP16 products.
    batch = BATCH*256//n
    pred,cost = [],[]
    # Predictions depend only on the payload, level and fixed reader.
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,len(wire),batch):
            chunk = wire[i:i+batch].reshape(-1,64*bits)
            x = unpack(chunk,bits,'cuda')
            logits,_ = model.descend(x,level(span))
            pred.append(logits.argmax(-1).reshape(batch,n))
            if targets is not None:
                truth = torch.as_tensor(targets[i:i+batch],device='cuda').flatten()
                q = logits.flatten(0,1).double()
                if alternate:
                    z = q.logsumexp(-1)-q.gather(1,truth[:,None]).squeeze(1)
                else:
                    z = F.cross_entropy(q,truth,reduction='none')
                cost.append(z.reshape(batch,n)/math.log(2))
    chosen = torch.cat(pred).cpu().numpy().astype('<u2')
    return chosen,torch.cat(cost).cpu().numpy() if cost else None


def qualify(out,cfg,f324,ids,top):
    for n in (256,512):
        assert len(np.unique(ids[:,:n],axis=0))==512
    common = int(np.isin(ids[:,:256],top).sum())
    counts = dict(streams=3,packing=1,writers=2,unique=512,common=common,remaining=512*256-common,
                  halves=512,reference=0,donor=0,bits=0,budget=0)
    tested = set()
    checks = {}
    for name in ARMS:
        model = frozen(f324,name)
        first = write_tree(model,ids[:,:256])
        back = read_only(model,first)
        with np.load(f324/(name+'.npz'),allow_pickle=False) as z:
            np.testing.assert_array_equal(z['ids'],ids[:,:256])
            for k,values in first.items():
                np.testing.assert_array_equal(z[k],values)
            np.testing.assert_array_equal(z['pred'][:,:2],back)
        checks[name] = [float((pred[0]==ids[:,:256]).mean()) for pred in back]
        counts['reference'] += 1
        sample = ids[:16].copy()
        second = write_tree(model,sample[:,256:])
        sample.fill(0)
        halves = {}
        for n in (256,512):
            for span,bits in layouts(n):
                k = 'wire'+str(level(span))
                orig = join(first[k][:16*(256//span)],second[k] if n==512 else None,span)
                raw = serialize(orig,n,span,bits,True)
                assert raw.shape==(16,1024 if n==256 or span==bits*32 else 2048)
                tested.add(bits)
                counts['budget'] += 1
                clean = decode(model,raw,n,span,bits)[0]
                donor = np.roll(raw,8,axis=0)
                assert np.all(np.any(donor!=raw,axis=1))
                shifted = decode(model,donor,n,span,bits)[0]
                np.testing.assert_array_equal(shifted,np.roll(clean,8,axis=0))
                assert np.any(clean!=shifted)
                if n==256:
                    halves[span,bits] = clean
                elif (span,bits) in halves:
                    np.testing.assert_array_equal(clean[:,:256],halves[span,bits])
                if bits==16:
                    np.testing.assert_array_equal(clean[:,:256],back[5,0,:16])
                counts['donor'] += 1
    counts['bits'] = len(tested)
    cfg.update(baselines=checks,observations=observations(SPEC,{k:(0,v) for k,v in counts.items()}))
    write(out/'setup.json',cfg)
    print('FP16 reference readback',checks,'checks',counts)


def evaluate(out,name,ids,model,original,span,bits,verify):
    n = ids.shape[1]
    path = out/(name+'_'+key(n,span,bits)+'.npz')
    wire = serialize(original,n,span,bits)
    difference = None
    if verify:
        with np.load(path,allow_pickle=False) as z:
            old = dict(z)
        np.testing.assert_array_equal(wire,old['wire'])
        wire = old['wire']
    pred,loss = decode(model,wire,n,span,bits,ids,verify)
    other = np.roll(wire,len(wire)//2,axis=0)
    assert np.all(np.any(wire!=other,axis=1))
    donor = decode(model,other,n,span,bits)[0]
    np.testing.assert_array_equal(donor,np.roll(pred,len(pred)//2,axis=0))
    if verify:
        np.testing.assert_array_equal(pred,old['pred'])
        np.testing.assert_array_equal(donor,old['donor'])
        difference = float(np.max(np.abs(loss-old['loss'])))
        assert difference<=1e-5
        loss = old['loss']
    else:
        with path.open('xb') as f:
            np.savez(f,wire=wire,pred=pred,donor=donor,loss=loss)
    return path.name,digest(path),difference,pred,loss,donor,wire


def measure(ids,top,span,bits,pred,loss,donor,wire):
    hits = pred==ids
    n = ids.shape[1]
    assert hits.shape==loss.shape==donor.shape and np.isfinite(loss).all() and loss.min()>=0
    assert wire.shape==(len(ids),n//span*bits*64)
    common = np.isin(ids,top)
    first = np.unique(ids,return_index=True)[1]
    return dict(tokens=n,span=span,bits=bits,slots=n//span*2,bytes=wire.shape[1],
                acc=float(hits.mean()),bpi=float(loss.mean()),shuffle=float((donor==ids).mean()),
                whole=int(hits.all(1).sum()),exact=int(hits.reshape(-1,span).all(1).sum()),
                top100=float(hits[common].mean()),tail=float(hits[~common].mean()),
                types=len(first),first=int(hits.ravel()[first].sum()),
                distinct=len(np.unique(wire.view(f'V{wire.shape[1]}'))))


def paired(a,b):
    assert a.shape==b.shape and a.ndim==2
    delta = a.mean(1)-b.mean(1)
    samples = np.random.default_rng(SEED).integers(len(a),size=(5000,len(a)))
    return dict(estimate=float(delta.mean()),ci95=np.quantile(delta[samples].mean(1),[.025,.975]).tolist())


def criteria(read,delta,reference=None):
    checks = dict(accuracy=read['acc']>=.90,gain=delta['estimate']>=.10,
                  positive=delta['ci95'][0]>0,isolation=read['acc']-read['shuffle']>=.30)
    if reference is not None:
        checks['retained'] = read['acc']>=reference-.05
    return dict(checks=checks,decision='success' if all(checks.values()) else 'negative')


def run(mode,out,f257,f266,f324):
    torch.set_float32_matmul_precision('highest')
    cfg,ids,top,parent = source(f257,f266,f324)
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        return qualify(out,cfg,f324,ids,top)
    known = load(out/'setup.json')
    assert known.pop('observations') and known.pop('baselines') and known==cfg
    verify = mode=='verify'
    if verify:
        saved = load(out/'scores.json')
    else:
        assert not (out/'scores.json').exists() and not list(out.glob('*.npz'))
    results = dict(setup=digest(out/'setup.json'),arms={k:{} for k in ARMS},paired={k:{} for k in ARMS},raw={})
    errors = {}
    for n in (256,512):
        if n==512 and results['decision']!='success':
            break
        for name in ARMS:
            model = frozen(f324,name)
            source2 = {}
            if n==512:
                path = out/(name+'_second.npz')
                source2 = write_tree(model,ids[:,256:])
                if verify:
                    with np.load(path,allow_pickle=False) as z:
                        for k,v in source2.items():
                            np.testing.assert_array_equal(v,z[k])
                else:
                    with path.open('xb') as f:
                        np.savez(f,**source2)
                results['raw'][path.name] = digest(path)
            with np.load(f324/(name+'.npz'),allow_pickle=False) as archive:
                first = {k:archive[k] for k in archive.files if k.startswith('wire')}
                reference = archive['pred'][5,0]
            for span,bits in layouts(n):
                label = key(n,span,bits)
                k = 'wire'+str(level(span))
                original = join(first[k],source2.get(k),span)
                file,checksum,error,pred,loss,donor,wire = evaluate(out,name,ids[:,:n],model,original,span,bits,verify)
                if n==512 and span==16*bits:
                    with np.load(out/(name+'_'+key(256,span,bits)+'.npz'),allow_pickle=False) as half:
                        np.testing.assert_array_equal(half['pred'],pred[:,:256])
                if bits==16:
                    np.testing.assert_array_equal(pred[:,:256],reference)
                    root = pred==ids[:,:n]
                results['raw'][file] = checksum
                errors[file] = error
                item = measure(ids[:,:n],top,span,bits,pred,loss,donor,wire)
                results['arms'][name][label] = item
                results['paired'][name][label] = paired(pred==ids[:,:n],root)
                print(name,label,'bytes',item['bytes'],'accuracy',item['acc'],'whole',item['whole'],flush=True)
            del model
        label = key(n,128,8)
        full = parent['arms']['Plain']['levels'][4]['clean']['acc'] if n==256 else None
        decision = criteria(results['arms']['Plain'][label],results['paired']['Plain'][label],full)
        if n==256:
            results.update(decision)
        else:
            results['extension'] = decision
    if verify:
        assert results==saved
        write(out/'agreement.json',errors)
        write(out/'verified.json',results)
    else:
        write(out/'scores.json',results)
    print('F343',results['decision'],results['checks'],results.get('extension'))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==6 and sys.argv[1] in ('preflight','run','verify')
    run(sys.argv[1],*map(Path,sys.argv[2:]))
