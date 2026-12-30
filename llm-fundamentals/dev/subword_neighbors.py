"""F290. Frozen animal search on independently extended story fragments."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

import keyrate_codec as codec
import neighbor_panel as source
import neighbor_probe as probe
import subword_bridge as bridge
import subword_keyrate as rate
import subword_open as reader
from subword_common import bind,load,digest,write,fingerprint,observations
from subword_recursion import panel

SPEC = source.SPEC
MODULES = [*rate.MODULES,'subword_holdout','natural_gallery','subword_gallery','neighbor_panel',
           'neighbor_probe','test_subword_neighbors','subword_neighbors','audit290']


def book(f286,arm,width):
    path = f286/f'{arm}-Fit{8*width}-dict.f16'
    assert path.stat().st_size==4194304
    return np.fromfile(path,dtype='<f2').reshape(2*width//3,4096,-1)


def compact(wire,center,table):
    x = codec.normalize(codec.values(wire)-center)
    ids = codec.nearest(codec.partition(x,len(table)),table)
    return codec.pack(ids.T)


def setup(f257,f263,f268,f278,f281,f283,f284,f286):
    cfg = bind(f257,SPEC,MODULES)
    assert '4090' in cfg['device']
    for n,root in [(263,f263),(268,f268),(278,f278),(281,f281),(283,f283),(284,f284),(286,f286)]:
        prior = load(root/'verified.json')
        meta = load(root/'setup.json')
        assert prior==load(root/'scores.json') and prior['setup']==digest(root/'setup.json')
        for k in ('f257','f263','f278','f281','f283','f284'):
            if k in meta:
                assert cfg[k]==meta[k]
        if n==263:
            assert digest(root/'Mean.pt')==prior['updates']['Mean']['weights']
        if n==281:
            assert digest(root/'pairs.npz')==prior['raw']
        if n==283:
            assert digest(root/'maps-8192.pt')==prior['training']['weights']['8192']
            for name in ('Raw',*probe.ARMS):
                assert digest(root/f'{name}-val.npz')==prior['raw'][name+'-val']
        if n==284:
            for name in probe.ARMS:
                assert digest(root/(name+'.pt'))==prior['training'][name]['weights']
                for split in ('val','hard'):
                    assert digest(root/f'{name}-{split}.npz')==prior['raw'][name+'-'+split]
        if n==286:
            for k,h in meta['code'].items():
                assert cfg['code'][k]==h
            for arm in ('Next','Synopsis'):
                assert digest(root/f'{arm}-centers.f64')==prior['raw'][arm+'-centers.f64']
                for width in probe.RATES:
                    for ext in ('-dict.f16','-hard-q.bin'):
                        k = f'{arm}-Fit{8*width}'+ext
                        assert digest(root/k)==prior['raw'][k]
        cfg['f'+str(n)] = digest(root/'verified.json')
    data = source.build(f257,f268,f278,f281)
    cfg['panel'] = {k:fingerprint(v) for k,v in data.items()}
    return cfg,data


@torch.no_grad()
def encode(rows,f263,f283,f284):
    """Only ordinary token rows reach the writers. Each method uses the 16-ID path."""
    old = reader.reader('Mean',None,f263,None).requires_grad_(False)
    packets = {'Mean':reader.send(old,rows,16)[0]}
    tables = {'Mean':old.base.table.weight[:10000].cpu().numpy()}
    states = torch.load(f283/'maps-8192.pt',map_location='cpu',weights_only=True)
    for name in probe.ARMS:
        head = bridge.fresh()
        head.load_state_dict(states[name])
        packets['Fixed'+name] = bridge.fit.key_wire(head,packets['Mean'])
        live = rate.frozen(name,f263,f284)
        packets[name+'Root'],packets[name] = rate.project(live,rows)
        tables[name] = live.tree.base.table.weight[:10000].cpu().numpy()
        del live,head
    return old,packets,tables


def calibrate(f257,f263,f283,f284,f286):
    ids = panel(f257,'validation').reshape(-1,16)
    model,packets,tables = encode(ids,f263,f283,f284)
    centers = {k:codec.values(w).mean(0) for k,w in packets.items()}
    with np.load(f283/'Raw-val.npz') as ref:
        np.testing.assert_array_equal(packets['Mean'],ref['qwire'])
    for arm in probe.ARMS:
        with np.load(f283/(arm+'-val.npz')) as ref,np.load(f284/(arm+'-val.npz')) as adapted:
            np.testing.assert_array_equal(packets['Fixed'+arm],ref['qwire'])
            np.testing.assert_array_equal(packets[arm+'Root'],adapted['qroot'])
            np.testing.assert_array_equal(packets[arm],adapted['qwire'])
        if arm=='Shift':
            continue
        archived = np.fromfile(f286/(arm+'-centers.f64'),dtype='<f8').reshape(2,512)
        np.testing.assert_array_equal(centers[arm],archived[0])
        with np.load(f284/(arm+'-hard.npz')) as ref:
            for width in probe.RATES:
                packet = compact(ref['qwire'],centers[arm],book(f286,arm,width))
                original = np.fromfile(f286/f'{arm}-Fit{8*width}-hard-q.bin',dtype='u1')
                np.testing.assert_array_equal(packet.ravel(),original)
    for k,t in tables.items():
        centers[k+'Word'] = centers[k+'Input'] = t[ids].mean((0,1),dtype='f8')
    saved = packets['Mean'].copy()
    original = reader.receive(model,saved,16,1)[1]
    ids.fill(0)
    packets['Mean'].fill(0)
    for shift in (0,512):
        guess = reader.receive(model,np.roll(saved,shift,axis=0),16,1)[1]
        np.testing.assert_array_equal(guess,np.roll(original,shift,axis=0))
    centers['Uncentered'] = np.zeros(512)
    return centers


def exemplars(key,data,decoded,restored,sim,nearest):
    """Top five in physical tie order for display. Statistics retain fractional ties."""
    def field(i):
        return dict(row=int(i),text=str(data['text'][i]),family=source.BANK[i%8],
                    F263=restored[i],intact=bool(np.array_equal(decoded[i],data['ids'][0,i])))
    for i,neighbors in enumerate(nearest):
        examples = [dict(**field(j),cosine=float(sim[i,j])) for j in neighbors]
        yield json.dumps(dict(key=key,query=field(i),nearest=examples),ensure_ascii=True,allow_nan=False)+'\n'


def run(out,verify,data,centers,f257,f263,f283,f284,f286):
    raw = {'panel':reader.store(out,'panel',data,verify)}
    natural = data['ids'][0]
    model,packets,tables = encode(data['ids'].reshape(-1,16),f263,f283,f284)
    # Reconstruct only from the independent F263 root at each address.
    saved = packets['Mean'][:336].copy()
    text = reader.receive(model,saved,16,1)[1]
    raw['detail'] = reader.store(out,'detail',dict(wire=saved,decoded=text),verify)
    for name,table in tables.items():
        packets[name+'Input'] = table[natural].mean(1,dtype='f8')
        packets[name+'Word'] = table[natural[np.arange(336),data['pos']]]
    packets['Uncentered'] = packets['Synopsis']
    for k,arm in probe.COMPACT.items():
        width = int(k[len(arm):])
        packets[k] = compact(packets[arm],centers[arm],book(f286,arm,width))
    freq = load(f257/'verified.json')['splits']['train']['frequencies']
    lex = probe.lexical(data,freq)
    pieces = [bytes.fromhex(v) for v in load(f257/'pieces.json')]
    restored = [b''.join(pieces[i] for i in row).decode(errors='replace') for row in text]
    views,examples = {},[]
    for name in [*lex,*packets]:
        payload = {}
        if name in lex:
            sim,scores = probe.scores(sim=lex[name])
        else:
            packet = payload['wire'] = packets[name]
            symbols = None
            if name in probe.COMPACT:
                table = book(f286,probe.COMPACT[name],packet.shape[1])
                z,symbols = codec.read(packet,table)
                x = z
            else:
                x = codec.values(packet) if packet.dtype==np.uint8 else packet
                payload['center'] = centers[name]
                z = x-centers[name]
            sim,scores = probe.scores(z.reshape(-1,336,z.shape[1]))
        result,nearest = probe.measure(sim,scores,data,text)
        if name not in lex:
            result['spread'] = probe.spread(packet,x,symbols)
        views[name] = result
        raw[name] = reader.store(out,name,dict(**payload,sim=sim,nearest=nearest,**scores),verify)
        if name in ('Mean','FixedNext','FixedSynopsis','Next','Synopsis','Shift',*probe.COMPACT):
            examples.extend(exemplars(name,data,text,restored,sim,nearest))
        print(name,result['full']['intact']['estimate'],result['full']['pool']['p5']['estimate'])
    where = out/'neighbors.jsonl'
    if not verify:
        with where.open('x') as f:
            f.writelines(examples)
    else:
        assert ''.join(examples)==where.read_text()
    pos = data['pos']
    detail = dict(**reader.fidelity(text,natural),
                  marker=float((natural[np.arange(336),pos]==text[np.arange(336),pos]).mean()),
                  bytes_per_record=saved.shape[1])
    result = dict(setup=digest(out/'setup.json'),raw=raw,views=views,detail=detail,
                  examples=digest(where),dictionary_bytes=4194304,**probe.finish(views))
    print(result['decision'],result['passed'])
    if verify:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)


def main(mode,out,f257,f263,f268,f278,f281,f283,f284,f286):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    cfg,data = setup(f257,f263,f268,f278,f281,f283,f284,f286)
    centers = calibrate(f257,f263,f283,f284,f286)
    cfg['centers'] = {k:fingerprint(v) for k,v in centers.items()}
    if mode=='preflight':
        from test_subword_neighbors import controls
        controls()
        n = dict(prior=8,stories=336,holdout=336,balanced=42,edits=336,
                 ranking=4,calibration=7,detail=2,rate=6)
        cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in n.items()})
        out.mkdir(parents=True,exist_ok=True)
        return write(out/'setup.json',cfg)
    known = load(out/'setup.json')
    assert known.pop('observations') and known==cfg
    run(out,mode=='verify',data,centers,f257,f263,f283,f284,f286)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==11
    main(sys.argv[1],*map(Path,sys.argv[2:]))
