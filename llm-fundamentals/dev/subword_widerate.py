"""F312. Compare two-sided discrete retrieval against continuous projected keys."""
import json
from pathlib import Path
import sys

import numpy as np

from audit257 import digest, load
import breadth_probe as probe
import keyrate_codec as codec
import widerate_data as data
from widerate_data import DIMS, MODELS, PANELS, PRIMARY


def encode(x,width,projection,book):
    if book is None:
        return codec.signs(x,projection,8*width)
    m = len(book)
    assert 12*m==8*width
    return codec.pack(codec.nearest(codec.partition(x,m),book).T)


def cosine(x):
    fields = x.reshape(2,*DIMS,-1)
    return fields@fields[:,:,::-1].swapaxes(-1,-2)


def literal(x,ids):
    """Drop terms without renormalizing. Symbols only compare within their own field."""
    m = ids.shape[1]
    z = ids.reshape(2,*DIMS,m)
    equal = z[:,:,:,:,None,:]==z[:,:,::-1,None,:,:]
    a = x.reshape(2,*DIMS,m,-1)
    terms = np.einsum('pgsifd,pgsjfd->pgsijf',a,a[:,:,::-1])
    np.testing.assert_allclose(terms.sum(-1),cosine(x),atol=1e-12,rtol=0)
    return equal.sum(-1),np.where(equal,0.,terms).sum(-1)


def deploy(packet,book):
    """The reader has only packed bytes and, for Fit, the matching code tables."""
    x,ids = codec.read(packet,book)
    if book is None:
        return dict(Sketch=cosine(x))
    count,different = literal(x,ids)
    return dict(Fit=cosine(x),Count=count,Different=different)


def collisions(wire):
    assert wire.dtype==np.uint8 and len(wire)==768
    _,n = np.unique(wire,axis=0,return_counts=True)
    return dict(unique=len(n),extra=int(768-len(n)),pairs=int((n*(n-1)//2).sum()),
                largest=int(n.max()),share=float(n.max()/768))


def physical(packet,book):
    n,width = packet.shape
    assert n==1536
    return dict(bytes_per_key=width,bytes=packet.nbytes,one_panel=768*width,
                dictionary=book.nbytes if book is not None else 0,
                projection=0 if book is not None else 512*8*width*4,center=512*8,
                **{p:collisions(x) for p,x in zip(PANELS,np.split(packet,2),strict=True)})


def overlap(count):
    target = count.diagonal(axis1=-2,axis2=-1)>0
    none = count.max(-1)==0
    n = int(target.sum())
    m = int(none.sum())
    return dict(target=n,distractors=target.size-n-m,none=m,bound=(n+m/8)/target.size)


def measure(sim,reference,external,count=False):
    assert sim.shape==(2,*DIMS,8) and external.shape==DIMS
    w = probe.votes(sim)
    hit = w.diagonal(axis1=-2,axis2=-1)
    rec = {}
    for j,p in enumerate(PANELS):
        a = hit[j]
        rec[p] = dict(**probe.interval(a),directions=a.mean((0,2)).tolist(),
                      families=a.mean((0,1)).tolist(),ties=int((w[j].max(-1)<1).sum()),
                      vote_overlap=float(np.minimum(w[j],reference[j]).sum(-1).mean()))
        if count:
            rec[p]['coverage'] = overlap(sim[j])
            assert rec[p]['estimate']<=rec[p]['coverage']['bound']+1e-12
    # All choices are final before looking at the external text-readability mask.
    target = external[:,::-1]
    joint = hit[0]*target
    rec.update(joint=probe.interval(joint),uniform=probe.interval(target/8),
               over_uniform=probe.interval(joint-target/8))
    return rec


def effects(views):
    table = {}
    for key,row in views.items():
        a = row['intact']
        d = table[key] = dict(neutral=probe.delta(a,row['neutral']),
                              full=probe.delta(a,views['Full']['intact']),
                              full_joint=probe.delta(row['joint'],views['Full']['joint']))
        if key.startswith('Fit'):
            suffix = key[3:]
            for policy in ('Count','Sketch','Different'):
                d[policy] = probe.delta(a,views[policy+suffix]['intact'])
    return table


def verdict(performance,paired):
    z = performance['intact']
    checks = dict(rate=z['estimate']>=.25,chance=z['ci95'][0]>.125,
                  neutral=paired['neutral']['ci95'][0]>0,literal=paired['Count']['ci95'][0]>0,
                  retained=paired['full']['ci95'][0]>-.05)
    return dict(primary='/'.join(PRIMARY),checks=checks,
                decision='success' if all(checks.values()) else 'negative')


def originals(f310):
    source = data.panel(f310)
    old = load(f310/'verified.json')['views']
    for name in MODELS:
        wire,center,decoded,sim = data.reference(f310,name)
        x = codec.normalize(codec.values(wire)-center)
        reference = cosine(x)
        np.testing.assert_allclose(reference,sim,atol=1e-11,rtol=0)
        w = probe.votes(reference)
        np.testing.assert_array_equal(w,probe.votes(sim))
        exact = (source==decoded).all(-1)
        full = measure(reference,w,exact)
        for key in ('intact','neutral','joint','uniform'):
            for field in ('estimate','episodes','ci95'):
                np.testing.assert_allclose(full[key][field],old[name][key][field],atol=1e-12,rtol=0)
        for field in ('directions','families','ties'):
            np.testing.assert_allclose(full['intact'][field],old[name][field],atol=1e-12,rtol=0)
        yield name,x,wire,full,w,exact


def observations(f286,f310,projection):
    from audit312 import verify_packet
    from test_subword_widerate import controls
    n = controls()
    n.update(prior=2,labels=48,reference=0,physical=0)
    for name,x,_,_,_,_ in originals(f310):
        n['reference'] += 2
        for mode,width in data.channels(name):
            book = data.book(f286,name,width) if mode=='Fit' else None
            ix = [0,7,8,15,768,775,776,783]
            src = x[ix]
            packet = encode(src,width,projection,book)
            wire = np.frombuffer(packet.tobytes(),dtype='u1').reshape(len(ix),width)
            src.fill(0)
            unit,symbols = codec.read(wire,book)
            restored,labels = verify_packet(x[ix],wire,projection,book,small=True)
            np.testing.assert_array_equal(labels,symbols)
            np.testing.assert_allclose(unit,restored,atol=1e-12,rtol=0)
            n['physical'] += 1
    cfg = load(data.SPEC)
    gates = cfg['input']+cfg['control']+cfg['measurement']
    assert n.keys()=={g['group'] for g in gates}
    assert all(g['op']=='==' and g['limit']==0 and n[g['group']]>=g['min_count'] for g in gates)
    return [dict(group=g['group'],metric=g['metric'],value=0,count=n[g['group']]) for g in gates]


def handoff(out,key,packet,width,verify):
    path = out/(key+'.bin')
    assert packet.dtype==np.uint8 and packet.shape==(1536,width)
    if not verify:
        with path.open('xb') as f:
            packet.tofile(f)
    wire = np.fromfile(path,dtype='u1').reshape(1536,width)
    np.testing.assert_array_equal(wire,packet)
    return wire,digest(path)


def write(path,data):
    with path.open('x') as f:
        json.dump(data,f,sort_keys=True,allow_nan=False)
        f.write('\n')


def main(mode,out,f286,f310):
    assert mode in ('preflight','run','verify')
    cfg = data.bind(f286,f310)
    projection = data.projection(f286)
    np.testing.assert_array_equal(projection,codec.projection())
    if mode=='preflight':
        cfg['observations'] = observations(f286,f310,projection)
        out.mkdir(parents=True,exist_ok=True)
        return write(out/'setup.json',cfg)
    prior = load(out/'setup.json')
    assert prior.pop('observations') and prior==cfg
    verify = mode=='verify'
    views,paired,raw,costs = {},{},{},{}
    for name,x,full_wire,full,reference,exact in originals(f310):
        rows = views[name] = dict(Full=full)
        storage = costs[name] = dict(Full={p:collisions(z) for p,z in zip(PANELS,np.split(full_wire,2))})
        for policy,width in data.channels(name):
            tag = policy+str(width)
            key = name+'-'+tag
            book = data.book(f286,name,width) if policy=='Fit' else None
            packet = encode(x,width,projection,book)
            wire,h = handoff(out,key,packet,width,verify)
            raw[key+'.bin'] = h
            storage[tag] = physical(wire,book)
            scores = deploy(wire,book)
            for k,matrix in scores.items():
                rows[k+str(width)] = measure(matrix,reference,exact,count=k=='Count')
        paired[name] = effects(rows)
        print(name,{k:round(v['intact']['estimate'],5) for k,v in rows.items()})
    assert len(raw)==21
    arm,tag = PRIMARY
    result = dict(setup=digest(out/'setup.json'),views=views,paired=paired,raw=raw,storage=costs,
                  **verdict(views[arm][tag],paired[arm][tag]))
    print(result['primary'],result['decision'],result['checks'])
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    main(sys.argv[1],*map(Path,sys.argv[2:]))
