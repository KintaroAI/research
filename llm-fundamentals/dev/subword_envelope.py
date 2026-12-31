"""F463. Count disk bytes and reader positions while sending 48 older IDs in 28 bits."""
from pathlib import Path
import sys

import numpy as np
import torch

import envelope_fit as fit
import envelope_io as io
import envelope_score as score
import envelope_wire as wire
import listener_adapter as bridge
import repair_wire
import subword_chain as chain
import subword_rehearse as prior
from subword_common import HERE, bind, digest, fingerprint, load, observations, stream, write
from subword_countwords import store

SPEC = HERE.parent/'tasks/00451-subword-envelope.json'
MODULES = prior.MODULES+['subword_envelope','envelope_fit','envelope_io','repair_wire',
                         'envelope_score','envelope_wire','audit463','test_subword_envelope']
eq = np.testing.assert_array_equal


def examples(train,origin,pieces,rows):
    bad = np.array([bytes([10,10]) in p for p in pieces])
    bad[origin['held']] = True
    invalid = bad[train]
    left = np.array([p.endswith(bytes([10])) for p in pieces])[train[:-1]]
    right = np.array([p.startswith(bytes([10])) for p in pieces])[train[1:]]
    invalid[1:] |= left&right
    invalid[:-1] |= left&right
    starts = origin['listener']-48
    inputs = np.lib.stride_tricks.sliding_window_view
    keep = starts[(starts>=212000000)&~inputs(invalid,72)[starts].any(1)]
    assert len(keep)==1889278
    protected = np.vstack([x[:,:48].reshape(-1,16) for x in rows])
    old = np.unique(np.ascontiguousarray(protected[:,:8]).view('V16'))
    for i in (2,18,34):
        z = train[keep[:,None]+i+np.arange(8)].view('V16').ravel()
        keep = keep[old[np.minimum(np.searchsorted(old,z),len(old)-1)]!=z]
    assert len(keep)==1794495
    indices = np.random.default_rng(4631).permutation(keep)[:fit.STEPS*fit.BATCH]
    assert len(np.unique(indices))==1572864
    return indices,inputs(train,72)[indices][:,2:].copy()


def sources(out,root,preflight):
    cfg0,p,models,senders,_,sets,_ = chain.sources(root)
    corpus = root/'exp_00257/001_corpus'
    cfg = bind(corpus,SPEC,MODULES)
    q = root/'exp_00449/001_chain'
    recent = root/'exp_00453/001_rehearse'
    previous = load(recent/'verified.json')
    setup = load(recent/'setup.json')
    assert previous==load(recent/'scores.json') and previous['setup']==digest(recent/'setup.json')
    assert previous['decision']=='negative' and previous['mixed']['MeanBFour']=='success'
    assert setup['f449']==digest(q/'verified.json') and setup['f440']==cfg0['f440']
    assert setup['packet']==digest(recent/'inputs.npz')
    with np.load(recent/'inputs.npz') as z:
        pilot = z['pilot'][:,2:].copy()
    pieces = [bytes.fromhex(h) for h in load(corpus/'pieces.json')]
    letters = np.array([any(65<=n<=90 or 97<=n<=122 for n in c) for c in pieces])
    counts = np.array(load(corpus/'verified.json')['splits']['train']['frequencies'],dtype='<i4')
    freq = np.frombuffer(wire.file(out/'frequency.bin',counts.tobytes(),not preflight),dtype='<i4')
    book = wire.file(out/'lengths.bin',repair_wire.lengths(freq),not preflight)
    assert len(freq)==len(book)==10000
    panels = {k:v[:,2:].copy() for k,v in sets.items()}
    masks = {}
    for key,data in panels.items():
        old = load(q/'verified.json')['raw'][key+'Raw16']
        assert old==digest(q/(key+'Raw16.npz'))
        tags = masks[key] = score.groups(data,letters,freq)
        assert (tags['early'].sum(),tags['new'].sum())==((1932,28553) if key=='base' else (791,14670))
    with np.load(p/'inputs.npz') as z:
        starts,train = examples(stream(corpus,'train'),z,pieces,[*panels.values(),pilot])
    h = store(out,'inputs',dict(starts=starts,pilot=pilot),not preflight)[0]
    author = senders['Joint']
    def params(layer):
        assert all(p.dtype==torch.float32 for p in layer.parameters())
        return sum(p.numel() for p in layer.parameters())
    cfg.update(f453=digest(recent/'verified.json'),f440=setup['f440'],writer=bridge.state(author),
               models=cfg0['models'],packet=h,training=fingerprint(train),
               fixed=dict(A=params(models['A']),B=params(models['B']),writer=params(author)),
               tables={f:digest(out/(f+'.bin')) for f in ('frequency','lengths')})
    return cfg,q,models,author,freq,book,panels,masks,pilot,train


def inputs(kind,ids,models,writer,freq):
    if kind=='Rare':
        return io.numbers(np.vstack([wire.keywords(a[:,:48],freq) for a in np.array_split(ids,max(1,len(ids)//65536))]))
    if kind=='Tail':
        return io.numbers(ids[:,46:48])
    return fit.features(fit.channels(kind),models,writer,io.numbers(ids[:,:48]))


def fixed(out,name,lm,rows,book,freq,q,verify,save,records):
    n = len(rows)
    x,y = rows[:,:62],io.numbers(rows[:,62:])
    for kind in ('Raw14','Raw16','Raw62','RawSwap','RareLiteral','Huffman'):
        field = wire.keywords(x[:,:48],freq) if kind=='RareLiteral' else None
        data = wire.huffman(x,book) if kind=='Huffman' else wire.emit(kind,x,field)
        path = name+kind
        blob,records[path] = io.emit(out,path,kind,data,n,verify)
        if kind=='Huffman':
            rec,price,suffix = io.variable(lm,blob,y,book)
            assert all(z==a[-len(z):].tolist() for a,z in zip(x,suffix,strict=True))
            records[path]['positions'] = float(np.mean([len(z) for z in suffix]))
        else:
            io.check_packet(kind,blob,x,field)
            rec,price = io.fixed(lm,None,kind,blob,y)
            if kind=='Raw16':
                store(q,path,rec,True)
        save(kind,rec,price)


def learned(out,name,kind,lm,model,rows,bank,verify,save,records):
    x,y = rows[:,:62],io.numbers(rows[:,62:])
    code = fit.codes(model,bank)
    for label,z in [(kind,code)]+([(kind+'Swap',np.roll(code,len(code)//2,axis=0))]
                                 if kind in score.MESSAGES else []):
        path = name+label
        blob,meta = io.emit(out,path,kind,wire.emit(kind,x,z),len(x),verify)
        records[path] = meta
        io.check_packet(kind,blob,x,z)
        if kind in wire.HARD:
            meta['traffic'] = score.traffic(wire.parse(kind,blob,len(x))[0])
        if label!=kind:
            original = (out/(name+kind+'.bin')).read_bytes()
            a,b = wire.parse(kind,original,len(x))
            c,d = wire.parse(kind,blob,len(x))
            eq(b,d)
            eq(c,np.roll(a,len(a)//2,axis=0))
        save(label,*io.fixed(lm,model,kind,blob,y))



def storage(cfg,records,training):
    totals = {}
    for k,width in wire.STRIDE.items():
        entries = [records[n+k] for n in ('base','other')]
        assert all(z['stride']==width for z in entries)
        payload = sum(z['size'] for z in entries)
        assert payload==width*12288
        count = cfg['fixed']
        trained = training.get(k,dict(writer=0,reader=0))
        parameters = trained['writer']+trained['reader']
        if k in ('JointBit','Random','Soft'):
            parameters += count['A']+count['writer']
        tables = dict(Huffman=10000,Rare=40000,RareLiteral=40000).get(k,0)
        extra = 4*parameters+tables
        totals[k] = dict(stride=width,records=payload,parameters=parameters,
                         model_bytes=4*parameters,tables=tables,bytes=payload+extra,
                         including_B=payload+extra+4*count['B'])
    return totals


def main(mode,out,root):
    torch.cuda.set_per_process_memory_fraction(.52)
    out.mkdir(exist_ok=True,parents=True)
    preflight,verify = mode=='preflight',mode=='verify'
    cfg,q,models,writer,freq,book,panels,masks,pilot,train = sources(out,root,preflight)
    lm = models['B']
    setup = out/'setup.json'
    score.checks()
    prices,records,raw,control = {},{},{},{}
    def save(label,rec,cost):
        prices[name][label] = cost
        if not preflight:
            raw[name+label] = store(out,name+label,rec,verify)[0]
    for name,rows in panels.items():
        prices[name] = {}
        fixed(out,name,lm,rows,book,freq,q,not preflight,save,records)
        control[name] = score.control(prices[name],masks[name])
        print(name,'raw controls',control[name])
    cfg.update(control=control,references=records.copy())
    if not preflight:
        old = load(setup)
        assert old.pop('observations') and old==cfg
    training = {}
    labels = io.numbers(train[:,48:])
    target = io.numbers(pilot[:,48:70])
    channel = None
    for kind in fit.METHODS:
        if channel!=fit.channels(kind):
            if channel is not None:
                del bank,small
                torch.cuda.empty_cache()
            channel = fit.channels(kind)
            print(channel,'preparing')
            bank = inputs(kind,train[:512] if preflight else train,models,writer,freq)
            small = inputs(kind,pilot,models,writer,freq)
        if preflight:
            model = fit.verify_step(kind,lm,bank,labels[:512])
        else:
            model,training[kind] = fit.fit(kind,lm,bank,labels,small,target,out,verify)
        for name,rows in panels.items():
            features = inputs(kind,rows,models,writer,freq)
            learned(out/'probe' if preflight else out,name,kind,lm,model,rows,features,
                    verify,save,records)
        chain.prior.immutable(models,cfg)
        assert cfg['writer']==bridge.state(writer)
        assert all(p.grad is None and not p.requires_grad for p in writer.parameters())
        print(kind,'packets passed',torch.cuda.max_memory_reserved())
    if preflight:
        counts = dict(histories=12288,offsets=1572864,pilot=512,early=2723,raw=2,replay=12288,
                      gradients=6,frozen=3,bytes=12288,causal=256,decisions=3)
        cfg['observations'] = observations(SPEC,{k:(0,n) for k,n in counts.items()})
        print('All prerequisites passed')
        return write(setup,cfg)
    reports = {name:score.evaluate(cost,masks[name]) for name,cost in prices.items()}
    results = score.combined(reports)
    data = dict(setup=digest(setup),reports=reports,records=records,training=training,raw=raw,
                storage=storage(cfg,records,training),**results)
    if verify:
        assert data==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),data)
    print(results)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    if sys.argv[1]=='preflight':
        (Path(sys.argv[2])/'probe').mkdir(parents=True,exist_ok=True)
    main(sys.argv[1],*map(Path,sys.argv[2:]))
