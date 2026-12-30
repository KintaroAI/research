"""F286. Compress F284 search keys on two frozen readers. No gradient updates."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

import keyrate_codec as codec
import keyrate_probe as probe
from keyrate_probe import ARMS,SPLITS,SPEC
from subword_adapt import MODULES as BASE
from adapt_writer import Writer
from subword_common import bind,digest,fingerprint,load,observations,write
from subword_recursion import panel
from subword_open import send
from subword_consequence import key_wire

MODULES = [*BASE,'keyrate_codec','keyrate_probe','subword_keyrate','test_subword_keyrate','audit286']


class Archive:
    """Read back every wire. Verify rebuilds bit for bit against physical artifacts."""
    def __init__(self,out,verify):
        self.out,self.verify,self.hashes = out,verify,{}

    def store(self,name,a):
        path = self.out/name
        assert name not in self.hashes
        x = np.ascontiguousarray(a)
        if not self.verify:
            with path.open('xb') as f:
                x.tofile(f)
        seen = np.fromfile(path,dtype=x.dtype).reshape(x.shape)
        assert path.stat().st_size==x.nbytes
        np.testing.assert_array_equal(x.view('u1'),seen.view('u1'))
        self.hashes[name] = digest(path)
        return seen


def selection(f281,f278):
    """Disjoint stories. Discard all fields except the selected text."""
    seen = {16:set(),64:set()}
    with np.load(f278/'inputs.npz') as test:
        for key in test:
            x = test[key]
            n = x.shape[-1]
            seen[n].update(map(bytes,x.reshape(-1,n)))
    indices = np.random.default_rng(2861).permutation(262144)[:32768]+4096
    assert len(np.unique(indices))==len(indices) and indices.min()>=4096
    with np.load(f281/'pairs.npz') as f:
        rows = []
        for k,ix in zip(('Passage','Next','Synopsis'),np.split(indices,[16384,24576]),strict=True):
            x = f[k]
            n = 64 if k=='Passage' else 16
            assert x.shape==(1040,256,n) and x.dtype==np.uint16 and x.max()<10000
            seen[n].update(map(bytes,x[:16].reshape(-1,n)))
            rows.append(x.reshape(-1,n)[ix])
    for field in rows:
        n = field.shape[1]
        picked = set(map(bytes,field))
        assert len(picked)==len(field) and picked.isdisjoint(seen[n])
        seen[n].update(picked)
    return rows[0],np.concatenate(rows[1:])


def inputs(f257,f263,f278,f281,f284):
    meta = bind(f257,SPEC,MODULES)
    assert '4090' in meta['device']
    for n,root in [(263,f263),(278,f278),(281,f281),(284,f284)]:
        prior = load(root/'verified.json')
        assert prior==load(root/'scores.json') and prior['setup']==digest(root/'setup.json')
        cfg = load(root/'setup.json')
        assert cfg['f257']==meta['f257']
        if n==263:
            assert digest(root/'Mean.pt')==prior['updates']['Mean']['weights']
        if n==278:
            for a in ('inputs.npz','labels.npz'):
                assert digest(root/a)==prior['raw'][a]
        if n==281:
            assert digest(root/'pairs.npz')==prior['raw'] and cfg['f278']==meta['f278']
        if n==284:
            for k in ('f263','f278','f281'):
                assert cfg[k]==meta[k]
            for k,h in cfg['code'].items():
                assert meta['code'][k]==h
            for arm in ARMS:
                assert digest(root/(arm+'.pt'))==prior['training'][arm]['weights']
                for s in ('val',*SPLITS):
                    tag = arm+'-'+s
                    assert digest(root/(tag+'.npz'))==prior['raw'][tag]
        meta['f'+str(n)] = digest(root/'verified.json')
    rows = selection(f281,f278)
    meta['selected'] = [fingerprint(x) for x in rows]
    return meta,rows,prior


def frozen(arm,f263,f284):
    model = Writer(f263)
    model.load_state_dict(torch.load(f284/(arm+'.pt'),map_location='cpu',weights_only=True))
    return model.requires_grad_(False).eval().cuda()


def project(model,rows):
    roots = send(model.tree,rows,16)[0]
    return roots,key_wire(model.key,roots)


def calibrate(model,arm,f257,f284):
    ids = panel(f257,'validation')
    centers = []
    with np.load(f284/(arm+'-val.npz')) as ref:
        for field,rows in [('q',ids.reshape(-1,16)),('p',ids)]:
            roots,wire = project(model,rows)
            np.testing.assert_array_equal(roots,ref[field+'root'])
            np.testing.assert_array_equal(wire,ref[field+'wire'])
            centers.append(codec.values(wire).mean(0))
    return np.array(centers,dtype='<f8')


def reference(arm,centers,f284,f278,prior,storage=None):
    views,source = {},{}
    for split in SPLITS:
        tag = arm+'-Raw-'+split
        field,stats = {},{}
        with np.load(f284/(arm+'-'+split+'.npz')) as base:
            for i,k in enumerate('qp'):
                raw = base[k+'wire']
                if storage:
                    raw = storage.store(tag+'-'+k+'.bin',raw)
                x = codec.values(raw)
                field[k] = codec.normalize(x-centers[i])
                stats[k] = probe.describe(raw,x)
            sim = probe.matrix(field['q'],field['p'])
            np.testing.assert_allclose(sim,base['sim'],atol=1e-12,rtol=0)
        if storage:
            sim = storage.store(tag+'.f64',sim)
        labels = probe.gallery.load_labels(f278,split)
        views[split] = probe.record(sim,sim,labels,stats)
        assert views[split]['score']==prior['views'][split][arm]['key']
        source[split] = field,sim,labels
    return views,source


def preflight(out,meta,prior,f257,f263,f278,f284):
    from test_subword_keyrate import controls
    controls(cuda=True)
    for name in ARMS:
        means = calibrate(frozen(name,f263,f284),name,f257,f284)
        reference(name,means,f284,f278,prior)
    n = dict(prior=5,rows=32768,calibration=4,reference=4,zero=2,ranking=3,
             erase=3,bits=4096,assignment=3)
    meta['observations'] = observations(SPEC,{k:(0,v) for k,v in n.items()})
    write(out/'setup.json',meta)


def evaluate(storage,arm,method,m,source,book,projection):
    tag = arm+'-'+method+str(m*12)
    views = {}
    for split,(inputs,raw,labels) in source.items():
        out,stats = {},{}
        for k in 'qp':
            if book is None:
                packet = codec.signs(inputs[k],projection,12*m)
            else:
                ids = codec.nearest(codec.partition(inputs[k],m),book)
                packet = codec.pack(ids.T)
            assert packet.shape==(len(inputs[k]),3*m//2)
            stored = storage.store(tag+'-'+split+'-'+k+'.bin',packet)
            out[k],ids = codec.read(stored,book)
            stats[k] = probe.describe(stored,out[k],ids)
        sim = storage.store(tag+'-'+split+'.f64',probe.matrix(out['q'],out['p']))
        views[split] = probe.record(sim,raw,labels,stats)
    print(tag,'hard',views['hard']['score']['two']['estimate'],
          'random',views['random']['score']['four']['estimate'])
    return views


def run(out,rows,prior,f257,f263,f278,f284,verify):
    storage = Archive(out,verify)
    views,training,verdict = {},{},{}
    costs = {'Raw':probe.costs(1024,0,0)}
    projection = storage.store('Gaussian.f32',codec.projection())
    shuffle = np.random.default_rng(2862).permutation(32768)
    lexical = load(f278/'verified.json')['lexical']
    for arm in ARMS:
        model = frozen(arm,f263,f284)
        centers = storage.store(arm+'-centers.f64',calibrate(model,arm,f257,f284))
        table = views[arm] = {}
        table['Raw'],source = reference(arm,centers,f284,f278,prior,storage)
        # The diagnostic training file is P then Q. The dictionary sees only shuffled vectors.
        wires = storage.store(arm+'-train.bin',np.concatenate([project(model,t)[1] for t in rows]))
        del model
        x = np.concatenate([codec.normalize(codec.values(w)-u)
                            for w,u in zip(np.split(wires,2),centers[::-1],strict=True)])[shuffle]
        train = training[arm] = {}
        for m in codec.GROUPS:
            start = time.monotonic()
            books,trace,dist = codec.train(x,m)
            label = str(m*12)
            trace = storage.store(arm+'-'+label+'-assign.u16',trace)
            train[label] = dict(distortion=dist,occupancy=[probe.occupancy(y.T,codec.K) for y in trace])
            print(arm,label,'squared error',dist,'fit seconds',time.monotonic()-start)
            for method in probe.METHODS:
                key = method+label
                book = None
                if method in books:
                    book = storage.store(arm+'-'+key+'-dict.f16',books[method])
                table[key] = evaluate(storage,arm,method,m,source,book,projection)
                costs[key] = probe.costs(3*m//2,book.nbytes if book is not None else 0,
                                         0 if book is not None else projection[:,:12*m].nbytes)
        verdict[arm] = probe.finish(table,lexical)
        print(arm,verdict[arm])
    result = dict(setup=digest(out/'setup.json'),raw=storage.hashes,views=views,training=training,
                  costs=costs,verdict=verdict,decision='success' if verdict['Synopsis']['passed'] else 'negative')
    if verify:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)


def main(mode,out,f257,f263,f278,f281,f284):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    meta,rows,prior = inputs(f257,f263,f278,f281,f284)
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        return preflight(out,meta,prior,f257,f263,f278,f284)
    known = load(out/'setup.json')
    assert known.pop('observations') and known==meta
    run(out,rows,prior,f257,f263,f278,f284,mode=='verify')


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    main(sys.argv[1],*map(Path,sys.argv[2:]))
