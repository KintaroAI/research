"""F307. Locate and read a related story from inside one mixed packet."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import descent_probe as probe
import subword_samepacket as earlier
import subword_open as reader
from keyrate_codec import values
from subword_common import HERE, bind, digest, fingerprint, load, observations, write
from subword_consequence import frozen_hash
from subword_precision import pack, unpack
from subword_recursion import panel

SPEC = HERE.parent/'tasks/00295-subword-descent.json'
MODULES = earlier.MODULES + ['subword_descent','descent_probe','audit307','test_subword_descent']


def inputs(f257, f263, f284, f289, f290, f303):
    cfg = bind(f257, SPEC, MODULES)
    assert '4090' in cfg['device'] and reader.BATCH == 32
    data = earlier.sources(f257, f263, f284, f289, f290, cfg)[0]
    s = load(f303/'verified.json')
    assert s == load(f303/'scores.json') and s['setup'] == digest(f303/'setup.json')
    prior = load(f303/'setup.json')
    for k in ('f257','f263','f284','f289','f290','panel'):
        assert prior[k] == cfg[k]
    assert all(cfg['code'][k]==v for k,v in prior['code'].items())
    for name in probe.ARMS:
        for label in {name, earlier.probe.root_name(name), name+'-read'}:
            assert digest(f303/(label+'.npz')) == s['raw'][label]
    cfg.update(f303=digest(f303/'verified.json'), frozen={}, centers={})
    return cfg, prior, data, s['returns']


def key(head, wire):
    if head is None:
        return wire
    # F303's natural and neutral panels are a prefix of a longer run.
    # Match its full 256-row GEMMs, including the last 160 neutral queries.
    padded = np.pad(wire, ((0,-len(wire)%earlier.BATCH),(0,0)), mode='edge')
    return earlier.project(head, padded)[:len(wire)]


def step(tree, wire, depth):
    """Round trip through physical packets, preserving expansion batch shape."""
    batch = 32 * (1 << (3-depth))
    assert len(wire) % batch == 0
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        output = []
        for i in range(0,len(wire),batch):
            x = unpack(wire[i:i+batch],16,'cuda')
            y = tree.expand(x,depth)
            output.append(tree.read(y).argmax(-1) if depth == 1 else y)
    x = torch.cat(output)
    return x.reshape(-1,16).cpu().numpy().astype('<u2') if depth == 1 else pack(x,16)


def arrangements(data):
    sources = data['ids'][:2].reshape(2,42,2,4,16)
    xy = np.stack([probe.candidates(s) for s in sources])
    assert xy.shape == (2,42,2,24,4,16)
    for j in range(4):
        assert (np.bincount(probe.ORDER[:,j]) == 6).all()
        for k, order in enumerate(probe.ORDER):
            assert np.array_equal(xy[:,:,:,k,j], sources[:,:,::-1,order[j]])
    return np.ascontiguousarray(xy).reshape(-1,64)


def independent(tree, head, name, data, f303):
    ids = data['ids'][:2].reshape(-1,16).copy()
    raw = reader.send(tree,ids,16)[0]
    ids.fill(0)
    with np.load(f303/(earlier.probe.root_name(name)+'.npz')) as f:
        np.testing.assert_array_equal(raw, f['wire'][:672])
    query = key(head,raw)
    with np.load(f303/(name+'.npz')) as f:
        np.testing.assert_array_equal(query, f['wire'][:672])
        center = f['center']
    reads = reader.receive(tree,raw[:336],16,1)[1]
    with np.load(f303/(name+'-read.npz')) as f:
        np.testing.assert_array_equal(reads, f['decoded'])
    return query.reshape(2,42,2,4,1024), center, reads


def messages(tree, head, source):
    work = source.copy()
    wire, original = reader.send(tree,work,16)
    work.fill(0)
    original.fill(0)
    del original, work
    halves = step(tree,wire,3)
    children = step(tree,halves,2)
    text = step(tree,children,1)
    alternate, read = reader.receive(tree,wire,16,3)
    np.testing.assert_array_equal(alternate, children)
    np.testing.assert_array_equal(read, text.reshape(-1,64))
    retyped = reader.send(tree,text,16)[0]
    def mapped(x):
        return key(head,x).reshape(len(source),-1,1024)
    return dict(root=wire, half=mapped(halves), child=mapped(children),
                retyped=mapped(retyped), text=text.reshape(-1,4,16),
                half_source=halves.reshape(-1,2,1024),
                child_source=children.reshape(-1,4,1024))


@torch.no_grad()
def main(mode, out, f257, f263, f284, f289, f290, f303):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    cfg, prior, data, ref = inputs(f257,f263,f284,f289,f290,f303)
    batches = arrangements(data)
    pre, replay = mode=='preflight', mode=='verify'
    if pre:
        from test_subword_descent import controls
        controls()
        out.mkdir(exist_ok=True,parents=True)
    else:
        known = load(out/'setup.json')
        assert known.pop('observations')
        assert all(cfg[k]==v for k,v in known.items() if k not in ('frozen','centers'))
    results, raw = {}, {}
    for name in probe.ARMS:
        tree, head = earlier.writer(name,f263,f284,f289)
        modules = (tree,) if head is None else (tree,head)
        cfg['frozen'][name] = [frozen_hash(x) for x in modules]
        assert cfg['frozen'][name] == prior['frozen'][name]
        query, a, separate = independent(tree, head, name, data, f303)
        held = reader.send(tree,panel(f257,'validation'),16)[0]
        b = values(key(head, step(tree,held,3))).mean(0)
        cfg['centers'][name] = [fingerprint(x) for x in (a,b)]
        assert fingerprint(a) == prior['centers'][name]
        if pre:
            messages(tree,head,batches[:32])
            with np.load(f303/(name+'.npz')) as z:
                q = probe.keys(query[0],a)
                scores = np.einsum('gsqd,gskd->gsqk',q,q[:,::-1])
                np.testing.assert_allclose(scores,z['intact'],rtol=0,atol=1e-12)
            wins = probe.vote(scores).diagonal(axis1=-2,axis2=-1)
            np.testing.assert_allclose(wins.mean((1,2)),ref[name]['original']['address']['episodes'])
        else:
            assert cfg['centers'][name] == known['centers'][name]
            physical = messages(tree,head,batches)
            panels = {k:x.reshape(2,42,2,24,*x.shape[1:]) for k,x in physical.items()}
            panels.update(query=query,center16=a,center32=b)
            saved = earlier.recorded(out,replay,raw,name,panels)
            results[name] = probe.evaluate(saved,data,separate,ref[name]['original'])
            for k in ('Stored','Expanded','Greedy','Retyped'):
                print(name,k,*[results[name][k][m]['estimate'] for m in ('address','joint')])
            del saved, panels, physical
        assert [frozen_hash(x) for x in modules] == cfg['frozen'][name]
    if pre:
        checks = dict(prior=6,orders=len(batches)//2,known=4,stored=3,branches=3,erasure=3)
        cfg['observations'] = observations(SPEC,{k:(0,n) for k,n in checks.items()})
        return write(out/'setup.json',cfg)
    assert known == cfg
    paired, checks = probe.compare(results)
    final = dict(setup=digest(out/'setup.json'),raw=raw,arms=results,checks=checks,paired=paired,
                 decision='success' if checks['Expanded'] else 'negative')
    if replay:
        assert final == load(out/'scores.json')
    print(checks)
    write(out/('verified.json' if replay else 'scores.json'),final)


if __name__ == '__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
