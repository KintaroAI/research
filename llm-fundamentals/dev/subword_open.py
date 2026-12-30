"""F276. Compare natural synopses with stored or reconstructed children."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from subword_common import HERE, bind, digest, fingerprint, load, observations, stream, write
from subword_model import Reader
from subword_tree import Tree, BATCH
from subword_precision import pack, unpack
from subword_recursion import panel
from subword_dense import sample, text_scores

SPEC = HERE.parent/'tasks/00264-subword-open.json'
NAMES = ['Mean','Vector','Sign','Dense']


def reader(name,f258,f263,f270):
    if name=='Dense':
        model,path = Reader(),f258/'terminal.pt'
    elif name=='Sign':
        model,path = Tree('Mean'),f270/'Sign.pt'
    else:
        model,path = Tree(name),f263/(name+'.pt')
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return model.cuda().eval()


def padded(rows):
    x = np.asarray(rows,dtype='i8')
    return torch.as_tensor(np.pad(x,((0,-len(x)%BATCH),(0,0))),device='cuda')


@torch.no_grad()
def language(model,rows):
    inputs,states = [],[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for batch in padded(rows).split(BATCH):
            x = model.table(batch)
            inputs.append(x.float().mean(1))
            states.append(model.hidden(x).float().mean(1))
    return [torch.cat(seq).cpu().numpy()[:len(rows)] for seq in (inputs,states)]


@torch.no_grad()
def send(model,rows,bits):
    length = rows.shape[1]
    assert length in (16,64)
    groups,roots = [],[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for batch in padded(rows).split(BATCH):
            x = model.merge(model.encode(batch.reshape(-1,8)),1)
            groups.append(x)
            if length==64:
                x = model.merge(model.merge(x,2),3)
            roots.append(x)
    children = pack(torch.cat(groups),16)[:len(rows)*(length//16)]
    return pack(torch.cat(roots),bits)[:len(rows)],children


@torch.no_grad()
def receive(model,raw,bits,depth):
    """Use only the packed message. Save real intermediate FP16 pairs."""
    assert depth in (1,3)
    children,ids = [],[]
    padded_wire = np.pad(raw,((0,-len(raw)%BATCH),(0,0)),mode='edge')
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for w in np.split(padded_wire,len(padded_wire)//BATCH):
            x = unpack(w,bits,'cuda')
            if depth==3:
                x = model.expand(model.expand(x,3),2)
            children.append(x)
            ids.append(model.read(model.expand(x,1)).argmax(-1).reshape(BATCH,-1))
    predicted = pack(torch.cat(children),16)[:len(raw)*(1<<(depth-1))]
    return predicted,torch.cat(ids).cpu().numpy()[:len(raw)].astype('<u2')


def extract(name,model,q,p):
    q,p = q.reshape(-1,16),p.reshape(-1,64)
    if name=='Dense':
        qi,qh = language(model,q)
        pi,ph = language(model,p)
        return dict(qi=qi,qh=qh,pi=pi,ph=ph)
    b = 1 if name=='Sign' else 16
    qwire,_ = send(model,q,16)
    pwire,stored = send(model,p,b)
    predicted,pp = receive(model,pwire,b,3)
    _,qp = receive(model,qwire,16,1)
    return dict(qwire=qwire,pwire=pwire,stored=stored,predicted=predicted,qp=qp,pp=pp)


def calibration(name,model,f257):
    p = panel(f257,'validation')
    return extract(name,model,p.reshape(-1,16),p)


def vectors(raw):
    if raw.shape[1]==64:
        return (np.unpackbits(raw,axis=1,bitorder='little').astype('f8')*2-1)/16
    assert raw.shape[1]==1024
    return np.ascontiguousarray(raw).view('<f2').astype('f8')


def centered(x,base):
    assert x.ndim==base.ndim==2
    z = x.astype('f8')-base.mean(axis=0,dtype='f8')
    return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1.e-30)


def cosine(q,p):
    # One 4-way query set against a gallery of four passages, each with k views.
    x = q.reshape(-1,4,q.shape[-1])
    y = p.reshape(len(x),4,-1,q.shape[-1])
    return (x @ y.reshape(len(x),-1,q.shape[-1]).transpose(0,2,1)).reshape(len(x),4,4,-1)


def weighted(q,p,counts):
    # Local vocabulary per episode avoids a large dense bag over the corpus.
    weight = (1+counts.astype('f8'))**(-.5)
    rows = []
    for x,y in zip(q.reshape(-1,4,16),p.reshape(-1,4,64),strict=True):
        ix = np.unique(np.concatenate((x.flatten(),y.flatten())))
        def tf(a):
            v = (a[:,:,None]==ix).sum(1)*weight[ix]
            return v/np.linalg.norm(v,axis=1,keepdims=True)
        rows.append(tf(x)@tf(y).T)
    return np.stack(rows)


def scores(raw,cal,counts):
    if 'pwire' not in raw:
        def key(k):
            return centered(raw[k],cal[k])
        return {n:cosine(key('q'+k),key('p'+k))[...,0] for n,k in [('Input','i'),('Hidden','h')]}
    def key(k):
        return centered(vectors(raw[k]),vectors(cal[k]))
    q = key('qwire')
    out = {'Root':cosine(q,key('pwire'))[...,0],
           'Unpacked':weighted(raw['qp'],raw['pp'],counts)}
    for name,field in [('Open','predicted'),('Stored','stored')]:
        children = cosine(q,key(field))
        out[name] = children.max(-1)
        out[name+'Avg'] = children.mean(-1)
    out['Rotated'] = np.roll(out['Open'],1,axis=-1)
    return out


def fidelity(pred,target):
    ok = pred==target.reshape(pred.shape)
    return dict(token=float(ok.mean()),leaf=float(ok.reshape(-1,8).all(1).mean()),
                exact=float(ok.all(1).mean()))


def inputs(f257,f258,f263,f270,f278):
    meta = bind(f257,SPEC,['subword_open','subword_tree','subword_codec','subword_precision',
                          'subword_recursion','subword_dense','synopsis_gallery','subword_holdout',
                          'audit276','test_subword_open'])
    assert '4090' in meta['device']
    for key,path in [('f258',f258),('f263',f263),('f270',f270),('f278',f278)]:
        rec = load(path/'verified.json')
        assert rec==load(path/'scores.json')
        assert load(path/'setup.json')['f257']==meta['f257']
        meta[key] = digest(path/'verified.json')
        assert (rec['training'] if key=='f258' else rec)['setup']==digest(path/'setup.json')
        if key=='f278':
            assert rec['decision']=='success'
            for k,h in rec['raw'].items():
                assert digest(path/k)==h
        elif key=='f258':
            assert rec['training']['weights']==digest(path/'terminal.pt')
            assert rec['raw']==digest(path/'predictions.npz')
        else:
            for n in ['Sign'] if key=='f270' else ['Mean','Vector']:
                study = rec['updates'][n]
                assert study['weights']==digest(path/(n+'.pt'))
                assert study['raw']==digest(path/(n+'.npz'))
    assert load(f270/'setup.json')['f263']==meta['f263']
    return meta


def oracle():
    ix = np.eye(4)
    assert np.array_equal(cosine(ix,ix)[0,:,:,0],ix)
    assert not np.any(cosine(ix,np.zeros_like(ix)))
    assert np.array_equal(cosine(ix,np.roll(ix,1,axis=0))[0,:,:,0],np.roll(ix,1,axis=1))
    # Largest of four correctly addresses the second or third child.
    v = np.zeros((4,4,4))
    v[:,2] = ix
    assert np.array_equal(cosine(ix,v.reshape(-1,4))[0].max(-1),ix)


def preflight(meta,f257,f258,f263,f270,f278):
    import synopsis_gallery as gallery
    oracle()
    rows = panel(f257,'report')[:BATCH]
    for name in NAMES:
        model = reader(name,f258,f263,f270)
        if name=='Dense':
            pred = text_scores(model,sample(f257,'report',8))[1]
            np.testing.assert_array_equal(pred,np.load(f258/'predictions.npz')['predictions'][:8])
            continue
        sign = name=='Sign'
        b = 1 if sign else 16
        ref = np.load((f270 if sign else f263)/(name+'.npz'))
        wire,children = send(model,rows,b)
        np.testing.assert_array_equal(wire,ref['wire' if sign else 'wire3'][:BATCH])
        down,words = receive(model,wire,b,3)
        np.testing.assert_array_equal(words,(ref['pred'] if sign else ref['pred'][3,0])[:BATCH])
        if not sign:
            np.testing.assert_array_equal(down,ref['down31'][:4*BATCH])
            np.testing.assert_array_equal(children,ref['wire1'][:4*BATCH])
        aq,ap = gallery.load_fields(f278,'hard_pilot')
        pilot = extract(name,model,aq,ap)
        aq[:,1:],ap[:,1:] = 0,0
        other = extract(name,model,aq,ap)
        for k,v in pilot.items():
            np.testing.assert_array_equal(v.reshape(4,4,-1)[:,0],other[k].reshape(4,4,-1)[:,0])
        assert pilot['qwire'].shape==(16,1024) and pilot['pwire'].shape==(16,64*b)
        assert np.allclose(vectors(pilot['pwire']),unpack(pilot['pwire'],b,'cpu').numpy().reshape(16,-1))
        aq.fill(0)
        ap.fill(0)
        pilot['stored'].fill(0)
        switched = np.roll(pilot['pwire'].reshape(4,4,-1),1,axis=1).reshape(16,-1)
        assert not np.array_equal(switched,pilot['pwire'])
        pilot['pwire'].fill(0)
        moved,ids = receive(model,switched,b,3)
        for v,k in [(moved,'predicted'),(ids,'pp')]:
            np.testing.assert_array_equal(v.reshape(4,4,-1),np.roll(pilot[k].reshape(4,4,-1),1,axis=1))
    counts = dict(source=3,readers=4,oracle=3,erasure=3,isolation=3,order=3,wire=3)
    meta['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})


def store(out,artifact,records,verify):
    path = out/(artifact+'.npz')
    if verify:
        with np.load(path) as ref:
            assert set(ref)==set(records)
            for key,x in records.items():
                np.testing.assert_array_equal(x,ref[key])
    else:
        with open(path,'xb') as f:
            np.savez(f,**records)
    return digest(path)


def main(mode,out,f257,f258,f263,f270,f278):
    import synopsis_gallery as gallery
    assert mode in ('preflight','run','verify')
    meta = inputs(f257,f258,f263,f270,f278)
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        preflight(meta,f257,f258,f263,f270,f278)
        return write(out/'setup.json',meta)
    setup = load(out/'setup.json')
    assert setup.pop('observations') and setup==meta
    verify = mode=='verify'
    counts = np.array(load(f257/'verified.json')['splits']['train']['frequencies'])
    result = dict(setup=digest(out/'setup.json'),raw={},views={},fidelity={})
    raw,views,quality = result['raw'],result['views'],result['fidelity']
    for name in NAMES:
        model = reader(name,f258,f263,f270)
        cal = calibration(name,model,f257)
        raw[name+'-val'] = store(out,name+'-val',cal,verify)
        for split in ('hard','random'):
            q,p = gallery.load_fields(f278,split)
            features = extract(name,model,q,p)
            matrices = scores(features,cal,counts)
            if name!='Dense':
                quality.setdefault(split,{})[name] = dict(query=fidelity(features['qp'],q),
                                                          passage=fidelity(features['pp'],p))
            if name=='Mean':
                matrices['Text'] = weighted(q,p,counts)
            tag = name+'-'+split
            raw[tag] = store(out,tag,dict(**features,**matrices),verify)
            labels = gallery.load_labels(f278,split)
            rec = views.setdefault(split,{})[name] = {k:gallery.evaluate(v,labels)
                                                        for k,v in matrices.items()}
            print(tag,{k:round(v.get('two',v['four'])['estimate'],4) for k,v in rec.items()})
        del model
    hard = views['hard']['Mean']
    primary = hard['Open']['two']
    gains = result['gains'] = {k:gallery.paired(hard['Open'],hard[k]) for k in hard if k!='Open'}
    result['lexical'] = {k:gallery.paired(hard['Open'],rule) for k,rule in
                         load(f278/'verified.json')['lexical']['hard'].items()}
    ok = (primary['estimate']>=.60 and primary['ci95'][0]>.5 and
          min(primary['forward'],primary['backward'])>.5 and
          min(gains[k]['two']['ci95'][0] for k in ('Root','Rotated'))>0)
    result['decision'] = 'success' if ok else 'negative'
    result['beyond'] = ok and min(r['two']['ci95'][0] for r in result['lexical'].values())>0
    if verify:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    main(sys.argv[1],*map(Path,sys.argv[2:]))
