"""F303. Frozen retrieval and greedy readback from one serialized 16-ID root."""
from pathlib import Path
import sys

import numpy as np
import torch

import samepacket_probe as probe
import subword_neighbors as neighbors
import subword_open as reader
import subword_preserve as preserve
from keyrate_codec import values
from neighbor_panel import BANK
from subword_common import HERE,bind,digest,fingerprint,load,observations,write
from subword_consequence import BATCH,frozen_hash,key_wire
from subword_keyrate import frozen
from subword_recursion import panel

SPEC = HERE.parent/'tasks/00291-subword-samepacket.json'
MODULES = sorted(set(neighbors.MODULES+preserve.MODULES+[
    'audit263','test_subword_recursion','subword_samepacket',
    'samepacket_probe','test_subword_samepacket','audit303']))


def check_panel(data,pieces):
    rows,pos,markers = data['ids'],data['pos'],data['markers']
    assert rows.shape==(11,336,16) and rows.dtype==np.uint16 and rows.max()<10000
    assert len(set(map(bytes,rows[1])))==336 and sorted(set(pos//8))==[0,1]
    assert data['pool'].shape==(42,2,4,42) and data['pool'].sum(3).min()>=3
    pet = pieces.index(b' pet')
    assert [pieces[k].decode() for k in markers]==[' '+w for w in BANK]
    for i,(k,src) in enumerate(zip(pos,data['text'],strict=True)):
        assert b''.join(pieces[x] for x in rows[0,i])==src.encode()
        assert k//8==(i//8+i//4%2)%2 and (pos[probe.DONORS[:,i]]==k).all()
        assert data['pool'].reshape(336,42)[i,i//8]
        first = 4*(i//4%2)
        np.testing.assert_array_equal(rows[:8,i,k],
            [markers[i%8],pet,markers[i%8],markers[(i+4)%8],*markers[first:first+4]])
        keep = np.arange(16)!=k
        assert (rows[[1,3,4,5,6,7],i][:,keep]==rows[0,i,keep]).all()
        np.testing.assert_array_equal(np.sort(rows[2,i,keep]),np.sort(rows[0,i,keep]))
        anchor = rows[0,i,data['left'][i]:data['left'][i]+8]
        assert (rows[8:,i].reshape(3,2,8)[:,k//8]==anchor).all()


def sources(f257,f263,f284,f289,f290,cfg):
    for n,root in ((263,f263),(284,f284),(289,f289),(290,f290)):
        src,meta = load(root/'verified.json'),load(root/'setup.json')
        assert src==load(root/'scores.json') and src['setup']==digest(root/'setup.json')
        for k in ('f257','f263','f284'):
            if k in meta:
                assert meta[k]==cfg[k]
        assert all(cfg['code'][k]==v for k,v in meta['code'].items())
        cfg['f'+str(n)] = digest(root/'verified.json')
        if n==263:
            assert digest(root/'Mean.pt')==src['updates']['Mean']['weights']
        if n in (284,289):
            for name in (('Next','Synopsis') if n==284 else ('Current','Both')):
                assert digest(root/(name+'.pt'))==src['training'][name]['weights']
                assert digest(root/(name+'-val.npz'))==src['raw'][name+'-val']
    prior = load(f290/'verified.json')
    for tag in ('panel','detail','Mean','MeanWord','Next','NextRoot','NextWord',
                'Synopsis','SynopsisRoot','SynopsisWord','Frequency','Trigram','Shift'):
        assert digest(f290/(tag+'.npz'))==prior['raw'][tag]
    with np.load(f290/'panel.npz') as f:
        data = dict(f)
    cfg['panel'] = {k:fingerprint(v) for k,v in data.items()}
    assert cfg['panel']==load(f290/'setup.json')['panel']
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    check_panel(data,pieces)
    with np.load(f290/'detail.npz') as f:
        reference = f['decoded']
    return data,pieces,reference,prior


def project(head,roots):
    # Keep a full projection batch for every natural or re-encoded row,
    # including the shared prefix of F290's longer edited panel.
    n = len(roots)
    if n==336:
        roots = np.pad(roots,((0,-n%BATCH),(0,0)),mode='edge')
    return key_wire(head,roots)[:n]


def words(tokens,table,positions):
    """The isolated word control is the only scorer that receives the positions."""
    return table[tokens[probe.ROW,positions]]


def writer(name,f263,f284,f289):
    if name=='Mean':
        tree = reader.reader('Mean',None,f263,None).requires_grad_(False)
        return tree,None
    new = frozen(name,f263,f284 if name in ('Next','Synopsis') else f289)
    return new.tree,new.key


def calibrate(name,tree,head,table,f257,f284,f289,f290):
    ids = panel(f257,'validation').reshape(-1,16)
    means = {name+'Word':table[ids].mean((0,1),dtype='f8')}
    wire,children = reader.send(tree,ids,16)
    saved = wire.copy()
    output = reader.receive(tree,wire,16,1)[1]
    ids.fill(0)
    wire.fill(0)
    children.fill(0)
    for j in (0,512):
        received,read = reader.receive(tree,np.roll(saved,j,axis=0),16,1)
        np.testing.assert_array_equal(received,np.roll(saved,j,axis=0))
        np.testing.assert_array_equal(read,np.roll(output,j,axis=0))
    means[probe.root_name(name)] = values(saved).mean(0)
    if head is not None:
        keys = project(head,saved)
        path = f284 if name in ('Next','Synopsis') else f289
        with np.load(path/(name+'-val.npz')) as f:
            for field,raw in (('qroot',saved),('qwire',keys),('qp',output)):
                np.testing.assert_array_equal(raw,f[field])
        means[name] = values(keys).mean(0)
    if name in ('Mean','Next','Synopsis'):
        for tag,x in means.items():
            with np.load(f290/(tag+'.npz')) as f:
                np.testing.assert_array_equal(f['center'],x)
    return means


def reference_check(f290,name,tree,head,table,data,centers,prior):
    """Only the three previously reported F290 methods enter this control."""
    source = data['ids'][0]
    root = reader.send(tree,source,16)[0]
    packets = {probe.root_name(name):root,name+'Word':words(source,table,data['pos'])}
    if head is not None:
        packets[name] = project(head,root)
    else:
        with np.load(f290/'detail.npz') as f:
            np.testing.assert_array_equal(f['wire'],root)
            np.testing.assert_array_equal(f['decoded'],reader.receive(tree,root,16,1)[1])
    for tag,wire in packets.items():
        with np.load(f290/(tag+'.npz')) as f:
            np.testing.assert_array_equal(wire,f['wire'][:336])
            score = probe.representations(wire,centers[tag],data)
            np.testing.assert_allclose(score['intact'],f['intact'],rtol=0,atol=1e-11)
            np.testing.assert_array_equal(score['nearest'],f['nearest'])
            rec = probe.base.matched(score['intact'])
            assert rec['episodes']==prior['views'][tag]['full']['intact']['episodes']


def recorded(out,verify,raw,label,arrays):
    raw[label] = reader.store(out,label,arrays,verify)
    with np.load(out/(label+'.npz')) as f:
        return dict(f)


def recover(tree,wire):
    """Every destination and every donor go through this same source-free reader."""
    decoded = reader.receive(tree,wire,16,1)[1]
    swapped = np.stack([reader.receive(tree,wire[rotation],16,1)[1] for rotation in probe.DONORS])
    np.testing.assert_array_equal(swapped,decoded[probe.DONORS])
    return dict(decoded=decoded,swapped=swapped)


def run_one(out,verify,name,tree,head,table,centers,data,pieces,reference,scores,examples):
    raw = scores['raw']
    root = probe.root_name(name)
    work = data['ids'].reshape(-1,16).copy()
    source,children = reader.send(tree,work,16)
    work.fill(0)
    children.fill(0)
    def save(tag,packet):
        return recorded(out,verify,raw,tag,probe.representations(packet,centers[tag],data))
    # This is the only persistent input to the reader and projection.
    original = save(root,source)
    source.fill(0)
    wire = original['wire']
    result = recorded(out,verify,raw,name+'-read',recover(tree,wire[:336]))
    decoded,swapped = result['decoded'],result['swapped']
    scores['detail'][name] = probe.readable(data,decoded,swapped)
    post = reader.send(tree,decoded,16)[0]
    views = {root:(original,post)}
    if head is not None:
        views[name] = (save(name,project(head,wire)),project(head,post))
    for tag,(view,again) in views.items():
        report = scores['views'][tag] = probe.summarize(view,data,decoded)
        payload,rates = probe.replay(view,again,data,decoded,swapped,reference)
        saved = recorded(out,verify,raw,tag+'-replay',payload)
        scores['returns'][tag] = rates
        rec = report['full']['intact']
        assert rec['joint']==rates['original']['joint']
        assert rec['joint_gain']==rates['original']['over_uniform']
        examples.extend(probe.examples(tag,data,pieces,decoded,view,saved))
        print(tag,'address',rec['estimate'],'readable',rec['joint']['estimate'],
              'marker',rates['original']['marker']['estimate'],'after',rates['both']['address']['estimate'])
    isolated = save(name+'Word',words(data['ids'][0],table,data['pos']))
    scores['views'][name+'Word'] = probe.summarize(isolated,data,decoded)


@torch.no_grad()
def main(mode,out,f257,f263,f284,f289,f290):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    cfg = bind(f257,SPEC,MODULES)
    assert '4090' in cfg['device'] and reader.BATCH==32 and BATCH==256
    data,pieces,reference,prior = sources(f257,f263,f284,f289,f290,cfg)
    preflight,verify = mode=='preflight',mode=='verify'
    cfg.update(centers={},frozen={})
    if preflight:
        from test_subword_samepacket import controls
        controls()
        out.mkdir(parents=True,exist_ok=True)
    else:
        known = load(out/'setup.json')
        assert known.pop('observations')
        assert {k:v for k,v in known.items() if k not in ('frozen','centers')}=={
            k:v for k,v in cfg.items() if k not in ('frozen','centers')}
    scores = dict(raw={},detail={},views={},returns={})
    examples = []
    for name in probe.MODELS:
        tree,head = writer(name,f263,f284,f289)
        table = tree.base.table.weight[:10000].cpu().numpy()
        modules = (tree,) if head is None else (tree,head)
        cfg['frozen'][name] = [frozen_hash(m) for m in modules]
        centers = calibrate(name,tree,head,table,f257,f284,f289,f290)
        cfg['centers'].update({k:fingerprint(x) for k,x in centers.items()})
        if preflight:
            if name in ('Mean','Next','Synopsis'):
                reference_check(f290,name,tree,head,table,data,centers,prior)
        else:
            assert cfg['frozen'][name]==known['frozen'][name]
            assert all(cfg['centers'][k]==known['centers'][k] for k in centers)
            run_one(out,verify,name,tree,head,table,centers,data,pieces,reference,scores,examples)
        assert [frozen_hash(m) for m in modules]==cfg['frozen'][name]
        del tree,head,modules
    if preflight:
        counts = dict(prior=5,snippets=336,galleries=42,scoring=5,isolation=5,validation=4,reference=3)
        cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})
        return write(out/'setup.json',cfg)
    assert known==cfg
    path = out/'neighbors.jsonl'
    if verify:
        assert ''.join(examples)==path.read_text()
    else:
        with path.open('x') as f:
            f.writelines(examples)
    scores.update(setup=digest(out/'setup.json'),examples=digest(path),
                  **probe.decision(scores['views'],scores['returns'],prior))
    print(scores['decision'],scores['checks'])
    if verify:
        assert scores==load(out/'scores.json')
        write(out/'verified.json',scores)
    else:
        write(out/'scores.json',scores)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    main(sys.argv[1],*map(Path,sys.argv[2:]))
