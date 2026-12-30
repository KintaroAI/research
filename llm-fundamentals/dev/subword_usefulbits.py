"""F374. Full opening with a fixed 32-subword tail across storage budgets."""
from pathlib import Path
import sys

import numpy as np
import torch

import bitdepth_wire as wire
import prefix_probe as test
import subword_bitdepth as deep
import subword_fixedbytes as fixed
import subword_fourbits as rounded
import subword_retrieve as ref
import subword_shortbits as short
from subword_common import HERE,bind,digest,load,observations,write
from subword_consequence import frozen_hash
from subword_open import store

SPEC = HERE.parent/'tasks/00362-subword-usefulbits.json'
MODULES = [*ref.MODULES,*fixed.MODULES,*deep.MODULES,*rounded.EXTRA,*short.EXTRA,
           'subword_usefulbits','audit374','test_subword_usefulbits']
N,M,TOTAL = 2048,512,3072
WINDOWS = dict(Full=544,Packed=470,Tail=32)
ARCHIVE = ('Earlier','Eight')
# checkpoint, archive stem, IDs per stored root, bytes per root
ARMS = dict(Hybrid=('Hybrid','Hybrid-Hybrid',64,96),Three=('Three','Three3',128,192),
            Two=('Two','Two-Two',64,128),Four=('Four','Four4',128,256),
            RandomFour=('RandomFour','RandomFour',64,256))
GROUPS = dict(medium=(0,128),far=(128,256),transfer=(256,512))


def inputs(f257,f258,f263,f284,f289,f293,f280,f314,f323,f346,f357,fshort):
    source,lm,x,y,labels,cues,_ = ref.inputs(f257,f258,f263,f284,f289,f293)
    cfg = bind(f257,SPEC,MODULES)
    for k in ('f258','f263','f284','f289','f293','frozen'):
        cfg[k] = source[k]
    for key,folder in [('f280',f280),('f314',f314),('f323',f323),('f346',f346),('f357',f357),('short',fshort)]:
        s,r = load(folder/'setup.json'),load(folder/'verified.json')
        assert r==load(folder/'scores.json') and digest(folder/'setup.json')==r['setup']
        assert all(cfg[k]==s[k] for k in ('device','f257','torch','numpy'))
        for k in cfg['code'].keys()&s['code'].keys():
            assert cfg['code'][k]==s['code'][k]
        cfg[key] = digest(folder/'verified.json')
    assert load(f293/'setup.json')['f280']==cfg['f280']
    assert load(fshort/'setup.json')['f357']==cfg['f357']
    assert load(f323/'setup.json')['f314']==cfg['f314']
    assert load(f323/'setup.json')['f293']==cfg['f293']
    for folder,files in [(f323,['Eight','results-EightAll']),(f293,['Hybrid','results-HybridOpen','results-Packed'])]:
        for file in files:
            assert digest(folder/(file+'.npz'))==load(folder/'verified.json')['raw'][file]
    cfg['weights'] = {}
    for key,folder,name in [('Earlier',f280,'Hybrid'),('Eight',f314,'Eight')]:
        path = folder/(name+'.pt')
        assert digest(path)==load(folder/'verified.json')['updates'][name]['weights']
        cfg['weights'][key] = path.stat().st_size
    locations = dict(Hybrid=fshort,Two=fshort,Three=f357,Four=f357,RandomFour=f346)
    for name,folder in locations.items():
        model,stem,_,_ = ARMS[name]
        prior = load(folder/'verified.json')
        fit = prior['training'][model]
        assert fit['reason']=='complete' and fit['steps']==(24000 if name=='RandomFour' else 30000)
        path = folder/(model+'.pt')
        assert digest(path)==fit['weights']
        cfg['weights'][name] = path.stat().st_size
        assert digest(folder/(stem+'.npz'))==prior['raw'][stem if name=='RandomFour' else stem+'.npz']
    freq = load(f257/'verified.json')['splits']['train']['frequencies']
    return cfg,lm,x,y,labels,cues,locations,freq


def pack(ids):
    """Fourteen bits per literal ID with zero high padding at row boundaries."""
    assert ids.ndim==2 and ids.min()>=0 and ids.max()<10000
    return np.packbits(((ids[...,None]>>np.arange(14))&1).reshape(len(ids),-1),axis=1,bitorder='little')


def unpack(packet,n):
    assert packet.dtype==np.uint8 and packet.shape==(len(packet),(14*n+7)//8)
    bits = np.unpackbits(packet,axis=1,bitorder='little')
    assert not bits[:,n*14:].any()
    ids = bits[:,:n*14].reshape(-1,n,14) @ (1<<np.arange(14))
    assert ids.max()<10000
    return ids


def huffman(history,freq):
    book = wire.lengths(freq)
    codes = wire.codes(book)
    stream = bytearray(book)
    for row in history:
        bits = ''.join(codes[v] for v in row)
        bits += '0'*(-len(bits)%8)
        stream.extend(wire.frame(int(bits,2).to_bytes(len(bits)//8,'big')))
    decoder = {prefix:token for token,prefix in enumerate(wire.codes(stream[:len(book)]))}
    count = 0
    for i,packet in enumerate(wire.records(stream[len(book):],len(history))):
        bits = format(int.from_bytes(packet,'big'),f'0{8*len(packet)}b')
        result,current = [],''
        for j,b in enumerate(bits):
            current += b
            if current in decoder:
                result.append(decoder[current])
                current = ''
                if len(result)==history.shape[1]:
                    assert len(bits)-j<=8 and not bits[j+1:].strip('0')
                    break
        np.testing.assert_array_equal(result,history[i])
        count += 1
    assert count==len(history)
    return bytes(stream)


def frozen(name,folder):
    if name=='RandomFour':
        model = rounded.Short('Four')
    elif name in ('Hybrid','Two'):
        model = short.wire_model(name)
    else:
        model = deep.Middle(dict(Three=3,Four=4)[name])
    model.load_state_dict(torch.load(folder/(name+'.pt'),map_location='cpu',weights_only=True))
    return model.cuda().eval().requires_grad_(False)


def encode(model,source,name):
    n = len(source)
    width = source.shape[1]
    assert width in (256,512)
    _,_,span,cost = ARMS[name]
    if name=='RandomFour':
        packet = rounded.encode(model,source.reshape(-1,256))[1]
    elif name in ('Hybrid','Two'):
        packet = short.encode(model,source,name)[1]
    else:
        packet = deep.send(deep.encode(model,source),model.bits)
    source.fill(0)
    return packet.reshape(n,width//span*cost)


def decode(model,raw,name,width=512):
    _,_,span,cost = ARMS[name]
    assert raw.shape==(len(raw),width//span*cost)
    data = np.ascontiguousarray(raw)
    if name=='RandomFour':
        read = fixed.decode(model,data.reshape(-1,1024),256,64,4)[0]
    elif name in ('Hybrid','Two'):
        read = short.choices(model,data.reshape(-1,cost),name)
    else:
        read = deep.decode(model,data.reshape(-1,cost*2),model.bits)[0]
    return read.reshape(len(data),width)


def isolation(ids,cues,span):
    changed = ids.reshape(len(cues),2,512)[:,0]!=ids.reshape(len(cues),2,512)[:,1]
    outside = np.arange(512)//span!=cues[:,None]//span
    assert not np.any(changed&outside)
    return int((changed.sum(1)>changed[np.arange(len(cues)),cues]).sum())


def passes(contrast):
    return contrast['names']['ci95'][0]>-.05 and contrast['cost']['ci95'][1]<.01


def limits():
    def sample(a,b):
        return dict(names=dict(ci95=[a,1]),cost=dict(ci95=[-1,b]))
    assert passes(sample(-.049,.009))
    assert not passes(sample(-.05,.009))
    assert not passes(sample(-.049,.01))


def snapshot(f293,f323,key):
    if key=='Earlier':
        with np.load(f293/'Hybrid.npz') as z:
            raw = np.concatenate([z['text'],z['names']]).reshape(TOTAL,-1)
            ids = np.concatenate([z['read'],z['restored']])
        file = f293/'results-HybridOpen.npz'
    else:
        assert key=='Eight'
        with np.load(f323/'Eight.npz') as z:
            raw = z['wire'].reshape(TOTAL,-1)
            ids = z['ids'].reshape(TOTAL,512)
        file = f323/'results-EightAll.npz'
    with np.load(file) as z:
        answers = {k:(z[k] if key=='Earlier' else z[k][0]) for k in ('names','pred','cost')}
    return raw,ids,answers


def predict(lm,x,y,labels):
    r = ref.predict(lm,x,y,labels,x[N:])
    return {k:r[k] for k in ('names','pred','cost')}


def qualify(cfg,lm,x,y,labels,cues,locations,freq,f293,f323):
    limits()
    assert x.shape==(TOTAL,544) and cues.shape==(M,) and np.min(cues)>=74
    assert np.all(x[N::2,-32:]==x[N+1::2,-32:])
    for n in WINDOWS.values():
        ids = x[:,-n:]
        np.testing.assert_array_equal(unpack(pack(ids),n),ids)
    cfg['huffman'] = len(huffman(x,freq))
    ref.baseline(lm,x,y,labels,f293)
    suffix = predict(lm,x[:,-470:],y,labels)
    with np.load(f293/'results-Packed.npz') as z:
        for key,v in suffix.items():
            np.testing.assert_array_equal(v,z[key])
    donor = x[N:].copy()
    donor[:,:512] = np.repeat(x[:M,:512],2,axis=0)
    names = ref.prefix_adapter.predict(lm,None,None,ref.gpu(donor),ref.gpu(labels.reshape(-1,1,2)))
    assert np.array_equal(names[:,0],names[:,1]) and not test.hits(names).any()
    for label in ARCHIVE:
        _,ids,answers = snapshot(f293,f323,label)
        assert ids.shape==(TOTAL,512) and answers['cost'].shape==(N,32)
        isolation(ids[N:],cues,64)
    # Every 16th natural history aligns to every fifth report row.
    # Duplicating one of 103 common rows completes the final batch of 8.
    common = np.arange(104)%103
    rows = common*16
    sel = (np.arange(32)[None,:]+np.array([0,128,256])[:,None]).ravel()
    edited = x[N:,:512].reshape(M,2,512)[sel].reshape(-1,512)
    for name,folder in locations.items():
        model = frozen(name,folder)
        before = frozen_hash(model)
        packet = encode(model,x[rows,:256].copy(),name)
        decoded = decode(model,packet,name,256)
        _,stem,span,cost = ARMS[name]
        with np.load(folder/(stem+'.npz')) as z:
            np.testing.assert_array_equal(packet,z['wire'].reshape(512,-1)[common*5])
            np.testing.assert_array_equal(decoded,z['pred'].reshape(512,256)[common*5])
        packet = encode(model,edited.copy(),name)
        decoded = decode(model,packet,name)
        roll = len(packet)//2
        donor = decode(model,np.roll(packet,roll,axis=0),name)
        np.testing.assert_array_equal(donor,np.roll(decoded,roll,axis=0))
        assert np.any(donor!=decoded)
        isolation(decoded,cues[sel],span)
        assert frozen_hash(model)==before
        print(name,'103 common histories and 96 edited pairs replayed',flush=True)
    assert frozen_hash(lm)==cfg['frozen']
    counts = dict(sources=12,names=M,stories=N,full=TOTAL,donor=M,causal=32,archive=515,
                  wire=TOTAL,isolated=5,decide=3,**{k:b-a for k,(a,b) in GROUPS.items()})
    cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})
    return cfg


def score(key,answer,read,x,y,cues,full):
    wins = test.hits(answer['names'])
    n = read.shape[1]
    assert read.shape==(TOTAL,n)
    if n==32:
        assert not wins.any()
        both = np.zeros(M,dtype=bool)
    else:
        cue_ok = (read[N:]==x[N:,-n:]).reshape(M,2,n)
        both = cue_ok[np.arange(M),:,cues+n-544].all(1)
    item = dict(wins=int(wins.sum()),retained=int((wins&full).sum()),cue=int(both.sum()),
                wins_cue=int((wins&both).sum()),bits=float(answer['cost'].mean()),
                first=float(answer['cost'][:,0].mean()),top=float((answer['pred']==y).mean()),
                groups={k:int(wins[a:b].sum()) for k,(a,b) in GROUPS.items()})
    if key not in WINDOWS:
        span = ARMS[key][2] if key in ARMS else 64
        hit = read[:,:512]==x[:,:512]
        item.update(text=float(hit[:N].mean()),names=float(hit[N:].mean()),
                    changes=isolation(read[N:,:512],cues,span))
    return item,dict(names=wins.astype('f8'),cost=answer['cost'].mean(1))


def compare(scores):
    conditions = [(k,'Full') for k in ARMS]+[('Hybrid','Packed'),('Three','Packed'),
                  ('Hybrid','Three'),('Two','Four'),('Hybrid','Earlier')]
    pairs = {a+'/'+b:{k:test.interval(scores[a][k]-scores[b][k]) for k in ('cost','names')} for a,b in conditions}
    checks = {k:passes(pairs[k+'/Full']) for k in ARMS}
    return dict(pairs=pairs,checks=checks,decision='success' if checks['Hybrid'] else 'negative')


def exchange(path,packet,verify):
    if not verify:
        with path.open('xb') as f:
            f.write(packet)
    stored = path.read_bytes()
    assert stored==packet
    return stored


@torch.no_grad()
def run(mode,out,*paths):
    torch.set_float32_matmul_precision('highest')
    cfg,lm,x,y,labels,cues,locations,freq = inputs(*paths)
    f293,f323 = paths[5],paths[8]
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        return write(out/'setup.json',qualify(cfg,lm,x,y,labels,cues,locations,freq,f293,f323))
    known = load(out/'setup.json')
    length = known.pop('huffman')
    assert known.pop('observations') and known==cfg
    verify = mode=='verify'
    path = out/'huffman.bin'
    assert len(exchange(path,huffman(x,freq),verify))==length
    raw = {path.name:digest(path)}
    rows,scores = {},{}
    tail = pack(x[:,-32:])
    with np.load(f293/'results-Full.npz') as z:
        full = test.hits(z['names'])
    for key in (*WINDOWS,*ARCHIVE,*ARMS):
        model = None
        answer = None
        path = out/(key+'.bin')
        if key in WINDOWS:
            packet = pack(x[:,-WINDOWS[key]:])
        else:
            if key in ARCHIVE:
                body,stored,answer = snapshot(f293,f323,key)
            else:
                model = frozen(key,locations[key])
                before = frozen_hash(model)
                body = encode(model,x[:,:512].copy(),key)
            packet = np.concatenate([body,tail],axis=1)
        data = exchange(path,packet.tobytes(),verify)
        raw[path.name] = digest(path)
        received = np.frombuffer(data,dtype='u1').reshape(TOTAL,-1).copy()
        if key in WINDOWS:
            read = unpack(received,WINDOWS[key])
        else:
            if model is not None:
                stored = decode(model,received[:,:-56],key)
                assert frozen_hash(model)==before
            read = np.concatenate([stored,unpack(received[:,-56:],32)],axis=1)
        if answer is None:
            answer = predict(lm,read,y,labels)
        if key in WINDOWS:
            with np.load(f293/('results-'+key+'.npz')) as z:
                for k,v in answer.items():
                    np.testing.assert_array_equal(v,z[k])
        item,scores[key] = score(key,answer,read,x,y,cues,full)
        item.update(bytes=packet.shape[1],model=cfg['weights'].get(key,0))
        rows[key] = item
        raw[key+'.npz'] = store(out,key,dict(ids=read.astype('<u2'),**answer),verify)
        print(key,item,flush=True)
    assert frozen_hash(lm)==cfg['frozen']
    result = dict(setup=digest(out/'setup.json'),rows=rows,raw=raw,huffman=length,**compare(scores))
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print(result['decision'],result['checks'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==15 and sys.argv[1] in ('preflight','run','verify')
    run(sys.argv[1],*map(Path,sys.argv[2:]))
