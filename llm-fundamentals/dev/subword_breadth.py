"""F310. Frozen cross-word matching on eight new groups, with source-free readout."""
from pathlib import Path
import sys

import numpy as np
import torch

import breadth_probe as probe
import subword_adjacent as adjacent
import subword_open as reader
import subword_samepacket as archive
from keyrate_codec import values
from subword_common import HERE,bind,load,digest,fingerprint,observations,write
from subword_consequence import frozen_hash,key_wire
from subword_keyrate import frozen
from subword_recursion import panel

SPEC = HERE.parent/'tasks/00298-subword-breadth.json'
MODULES = sorted(set(archive.MODULES+adjacent.MODULES+[
    'subword_breadth','breadth_probe','test_subword_breadth','audit310']))


def inputs(f257,f258,f263,f284,f289,f290,f299,f303,f313):
    cfg = bind(f257,SPEC,MODULES)
    assert '3090' in cfg['device']
    for n,root in ((258,f258),(263,f263),(284,f284),(289,f289),(290,f290),
                   (299,f299),(303,f303),(313,f313)):
        record = load(root/'verified.json')
        assert record==load(root/'scores.json')
        links = load(root/'setup.json')
        assert links['f257']==cfg['f257']
        assert (record['training'] if n==258 else record)['setup']==digest(root/'setup.json')
        cfg['f'+str(n)] = digest(root/'verified.json')
        if n==258:
            assert digest(root/'terminal.pt')==record['training']['weights']
        if n==263:
            assert digest(root/'Mean.pt')==record['updates']['Mean']['weights']
        if n in (284,289,299):
            for name in {284:('Next','Synopsis'),289:('Both',),299:probe.ARMS}[n]:
                assert digest(root/(name+'.pt'))==record['training'][name]['weights']
        if n==290:
            assert digest(root/'panel.npz')==record['raw']['panel']
        if n in (303,299):
            for k in (probe.ARMS if n==299 else ('Mean','Next','Synopsis','Both')):
                assert digest(root/(k+'.npz'))==record['raw'][k]
        if n==313:
            assert not any(v['hits'] for v in record['training'].values())
            assert record['decision']=='success' and digest(root/'panel.npz')==record['raw']
    with np.load(f313/'panel.npz') as f:
        data = {k:f[k] for k in ('ids','markers','neutral','pos')}
    with np.load(f290/'panel.npz') as f:
        animals = f['ids'].reshape(-1,16)
    x = probe.edit(data)
    cfg.update(edits=fingerprint(x),earlier={},models={})
    return cfg,x,data['pos'],animals


def endpoint(name,f263,f284,f289,f299):
    if name not in probe.ARMS:
        return archive.writer(name,f263,f284,f289)
    model = frozen(name,f263,f299)
    return model.tree,model.key


def projection(head,w):
    return key_wire(head,w) if head is not None else w.copy()


def compare_original(name,tree,head,animals,center,f299,f303):
    w = projection(head, reader.send(tree,animals,16)[0])
    with np.load((f299 if name in probe.ARMS else f303)/(name+'.npz')) as f:
        if name in probe.ARMS:
            np.testing.assert_array_equal(w,f['wire'])
            np.testing.assert_array_equal(center,f['center'])
        x = probe.center(values(w[:336]).reshape(42,2,4,-1),center)
        sim = x@x[:,::-1].swapaxes(-1,-2)
        same = (probe.votes(sim)==probe.votes(f['intact'])).all(-1).mean()
    assert same>=.98
    return float(same)


def read(tree,head,x):
    a = x.reshape(-1,16).copy()
    root,child = reader.send(tree,a,16)
    a.fill(0)
    child.fill(0)
    saved = root.copy()
    root.fill(0)
    keys = projection(head,saved)
    y = reader.receive(tree,saved[:768],16,1)[1].reshape(*probe.SHAPE,16)
    shifted = np.roll(saved[:768].reshape(*probe.SHAPE,1024),1,axis=2)
    donor = reader.receive(tree,shifted.reshape(-1,1024),16,1)[1]
    np.testing.assert_array_equal(donor.reshape(y.shape),np.roll(y,1,axis=2))
    return saved,keys,y


def examples(traces,ids,pieces):
    def string(row):
        return b''.join(pieces[i] for i in row).decode('utf8','backslashreplace')
    for e,s,c in np.ndindex(probe.SHAPE):
        trial = dict(query=string(ids[e,s,c]),target=string(ids[e,1-s,c]),group=c)
        for name,(votes,decoded) in traces.items():
            j = int(votes[e,s,c].argmax())
            trial[name] = dict(choice=j,tied=int((votes[e,s,c]>0).sum()),
                               original=string(ids[e,1-s,j]),read=string(decoded[e,1-s,j]))
        yield trial


@torch.no_grad()
def main(mode,out,f257,f258,f263,f284,f289,f290,f299,f303,f313):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    cfg,x,pos,animals = inputs(f257,f258,f263,f284,f289,f290,f299,f303,f313)
    pre,replay = mode=='preflight',mode=='verify'
    if pre:
        from test_subword_breadth import controls
        controls()
        out.mkdir(parents=True,exist_ok=True)
    else:
        known = load(out/'setup.json')
        assert known.pop('observations')
        assert all(known[k]==v for k,v in cfg.items() if k not in ('models','earlier'))
    val = panel(f257,'validation').reshape(-1,16)
    raw,views,traces = {},{},{}
    pieces = [bytes.fromhex(i) for i in load(f257/'pieces.json')]
    if not pre:
        raw['edits'] = reader.store(out,'edits',dict(ids=x,pos=pos),replay)
        freq = load(f257/'verified.json')['splits']['train']['frequencies']
        for k,sim in probe.lexical(x,pieces,freq,pos).items():
            raw[k] = reader.store(out,k,dict(sim=sim),replay)
            views[k] = probe.performance(sim)
        model = reader.reader('Dense',f258,None,None)
        dense = reader.language(model,x.reshape(-1,16))
        for k,v,h in zip(('Input','Hidden'),dense,reader.language(model,val),strict=True):
            rows,center = v.reshape(*x.shape[:-1],-1),h.mean(0,dtype='f8')
            sim = probe.cross(rows,center)
            views[k] = probe.performance(sim,rows)
            raw[k] = reader.store(out,k,dict(features=rows,center=center,sim=sim),replay)
        del model
    for name in probe.MODELS:
        tree,head = endpoint(name,f263,f284,f289,f299)
        modules = [tree] if head is None else [tree,head]
        cfg['models'][name] = [frozen_hash(m) for m in modules]
        old = reader.send(tree,val,16)[0]
        center = values(projection(head,old)).mean(0)
        cfg['earlier'][name] = compare_original(name,tree,head,animals,center,f299,f303)
        root,wire,y = read(tree,head,x[:1] if pre else x)
        assert [frozen_hash(m) for m in modules]==cfg['models'][name]
        if pre:
            assert wire.shape==(768,1024) and y.shape==x.shape[1:]
            print(name,'prior',cfg['earlier'][name])
            continue
        for k,z,m in [(name,wire,center)]+([] if head is None else [(name+'Root',root,values(old).mean(0))]):
            rows = values(z).reshape(*x.shape[:-1],-1)
            sim = probe.cross(rows,m)
            raw[k] = reader.store(out,k,dict(wire=z,center=m,decoded=y,sim=sim),replay)
            views[k] = probe.performance(sim,rows,x[0],y,pos)
            if k==name:
                traces[k] = (probe.votes(sim[0]),y)
            print(k,*(views[k][j]['estimate'] for j in ('intact','neutral','fixed','rotated','joint')))
    if pre:
        n = dict(prior=9,labels=48,known=4,earlier=7,physical=7,edits=768)
        cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in n.items()})
        return write(out/'setup.json',cfg)
    assert known==cfg
    path = out/'examples.json'
    text = list(examples(traces,x[0],pieces))
    if replay:
        assert load(path)==text
    else:
        write(path,text)
    paired,checks = probe.decide(views)
    result = dict(raw=raw,views=views,paired=paired,checks=checks,setup=digest(out/'setup.json'),
                  examples=digest(path),decision='success' if checks['Adjacent'] else 'negative')
    if replay:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if replay else 'scores.json'),result)
    print(checks)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
