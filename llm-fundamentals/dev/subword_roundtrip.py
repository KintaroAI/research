"""F305. Write the last greedy text, discard all descendants, and read the serialized root."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import audit280
import edge_tree
import handoff_panel
import roundtrip_score as score
import trit_wire
from subword_common import HERE,bind,digest,fingerprint,load,observations,write
from subword_recursion import panel
from subword_tree import BATCH,Tree

SPEC = HERE.parent/'tasks/00293-subword-roundtrip.json'
MODULES = ['subword_codec','subword_tree','subword_recursion','trit_wire','edge_tree',
           'audit266','audit270','audit280','audit285','handoff_panel','integrity_panel','repair_wire',
           'subword_roundtrip','roundtrip_score','test_subword_roundtrip','audit305']
POLICIES = {
    # study, checkpoint, report, root, greedy predictions, bytes, planned training steps
    'Mean':     (263,'Mean',   'Mean',       'wire3', 'pred',   1024,30000),
    'Preserve': (289,'Both',   'Both-report','new',   'nn',     1024,8192),
    'Hybrid':   (280,'Hybrid', 'Hybrid',     'wire',  'pred',   96,  40000),
    'Uniform':  (296,'Uniform','Uniform',    'wire3', 'pred',   1024,30000),
    'Edges':    (298,'Both',   'Both',       'write3','choice3',96,  40000),
}


def source_files(mode,out,f257,f263,f280,f285,f289,f296,f298):
    cfg = bind(f257,SPEC,MODULES)
    assert '4090' in cfg['device'] and BATCH==32
    include = ((f298/'verified.json').exists() if mode=='preflight'
               else load(out/'setup.json')['include_edges'])
    cfg.update(include_edges=include,writers={})
    paths = {263:f263,280:f280,285:f285,289:f289,296:f296}
    if include:
        paths[298] = f298
    previous = {}
    for n,path in paths.items():
        orig = previous[n] = load(path/'verified.json')
        assert orig==load(path/'scores.json') and orig['setup']==digest(path/'setup.json')
        meta = load(path/'setup.json')
        assert meta['device']==cfg['device'] and meta['f257']==cfg['f257']
        if n!=263:
            assert meta['f263']==cfg['f263']
        if n==298:
            assert meta['f280']==cfg['f280']
        assert {'subword_common','subword_model','subword_codec','subword_tree'}<=meta['code'].keys()
        for key,value in meta['code'].items():
            if key in cfg['code']:
                assert cfg['code'][key]==value
        cfg['f'+str(n)] = digest(path/'verified.json')
    for k in ('panel','keys-F263','read-F263'):
        assert digest(f285/(k+'.npz'))==previous[285]['raw'][k]
    files = {}
    for name,(n,model,report,_,_,width,steps) in POLICIES.items():
        if n not in paths:
            assert name=='Edges' and not include
            continue
        r = previous[n]
        saved = r['training' if n==289 else 'updates'][model]
        archive = r['raw'][report] if n==289 else saved['raw']
        if n in (280,298):
            assert archive==r['raw'][report]
        ckpt,raw = paths[n]/(model+'.pt'),paths[n]/(report+'.npz')
        assert digest(ckpt)==saved['weights'] and digest(raw)==archive
        assert saved['steps']==steps or (name=='Uniform' and saved['steps']==10000)
        cfg['writers'][name] = dict(study=n,weights=saved['weights'],archive=archive,width=width,
                                    steps=saved['steps'],stopped=saved['steps']<steps)
        files[name] = ckpt,raw
    return cfg,files


def panel_rows(f257,f285):
    ids = panel(f257,'report').astype('<u2')
    pieces = [bytes.fromhex(s) for s in load(f257/'pieces.json')]
    frequencies = np.array(load(f257/'verified.json')['splits']['train']['frequencies'])
    assert frequencies.shape==(10000,) and len(pieces)==10000 and ids.shape==(2048,64)
    parser = handoff_panel.Parser(pieces)
    names = np.array([pieces.index((' '+name).encode()) for name in score.NAMES],dtype='<u2')
    assert len(names)==len(np.unique(names))==24 and ids.max()<10000
    with np.load(f285/'panel.npz',allow_pickle=False) as source:
        chosen = score.events(dict(source),parser)
    base = score.pack14(ids)
    np.testing.assert_array_equal(score.unpack14(base),ids)
    data = dict(ids=ids,names=names,packed14=base,**chosen)
    groups = score.masks(ids,frequencies,names)
    masks = score.coverage(ids,groups)
    for key in ('names','common','rare'):
        assert masks[key]['count']>=20 and masks[key]['rows']>=10
    return data,pieces,groups,masks


def tree_state(state,name):
    if name=='Preserve':
        assert all(k.startswith(('tree.','key.')) for k in state)
        assert any(k.startswith('key.') for k in state)
        return {k.removeprefix('tree.'):v for k,v in state.items() if k.startswith('tree.')}
    return state


class Frozen:
    """Only actual ordered packets may pass between write and open."""
    def __init__(self,name,path,check):
        self.name,self.width,self.check = name,POLICIES[name][5],check
        tree = edge_tree.Edges('Both') if name=='Edges' else Tree('Mean')
        state = torch.load(path,map_location='cpu',weights_only=True)
        tree.load_state_dict(tree_state(state,name),strict=True)
        self.tree = tree.eval().requires_grad_(False).cuda()

    @torch.no_grad()
    def write(self,ids):
        assert ids.shape==(len(ids),64) and len(ids)%BATCH==0 and ids.dtype==np.uint16
        assert ids.max()<10000
        blocks = torch.as_tensor(ids.astype('i8'),device='cuda').split(BATCH)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            if self.name=='Edges':
                raw = np.concatenate([edge_tree.written(self.tree,x,self.check)[-1] for x in blocks])
            else:
                # Use the unrounded parent. Encoding a quantized root again changes the channel.
                roots = torch.cat([self.tree.tree(x)[-1] for x in blocks])
                assert torch.isfinite(roots).all()
                raw = edge_tree.encode_bytes(roots,self.name=='Hybrid',self.check)
        assert raw.dtype==np.uint8 and raw.shape==(len(ids),self.width)
        return raw

    @torch.no_grad()
    def open(self,packet):
        assert packet.shape==(len(packet),self.width) and len(packet)%BATCH==0 and packet.dtype==np.uint8
        if self.name=='Edges':
            batches = np.split(packet,len(packet)//BATCH)
        else:
            batches = edge_tree.decode_bytes(packet,'cuda',self.check).split(BATCH)
        bounds,choices = [],[]
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            for block in batches:
                if self.name=='Edges':
                    logits = edge_tree.opened(self.tree,block,3,self.check)[0]
                else:
                    logits = self.tree.descend(block,3)[0]
                assert logits.shape==(BATCH*8,8,10000)
                bounds.extend([logits.amin(),logits.amax()])
                choices.append(logits.argmax(-1).reshape(BATCH,64))
        assert torch.isfinite(torch.stack(bounds)).all()
        return torch.cat(choices).cpu().numpy().astype('<u2')


def iterate(codec,source,steps):
    """Feedback uses IDs only. Keep a separate trace for the scorer."""
    states = np.empty((steps+1,*source.shape),dtype='<u2')
    packets = np.empty((steps,len(source),codec.width),dtype='u1')
    states[0] = source
    active = source.copy()
    for t in range(steps):
        packets[t] = codec.write(active)
        active.fill(0)
        active = codec.open(packets[t])
        assert active.dtype==np.uint16 and active.shape==source.shape and active.max()<10000
        states[t+1] = active
    return states,packets


def rotate(codec,packet,decoded):
    assert len(packet)%2==0
    offset = len(packet)//2
    donor = codec.open(np.roll(packet,offset,axis=0))
    np.testing.assert_array_equal(donor,np.roll(decoded,offset,axis=0))
    return donor


def anchor(name,path,x,wire):
    _,_,_,w,p,_,_ = POLICIES[name]
    with np.load(path,allow_pickle=False) as file:
        if 'ids' in file:
            np.testing.assert_array_equal(file['ids'],x[0])
        np.testing.assert_array_equal(file[w],wire[0])
        choices = file[p][3,0] if name in ('Mean','Uniform') else file[p]
        np.testing.assert_array_equal(choices,x[1])


def handoff_anchor(f285,data,x,wire):
    rows = data['event_rows']
    for k,actual in (('keys',wire[0]),('read',x[1])):
        with np.load(f285/(k+'-F263.npz'),allow_pickle=False) as ref:
            np.testing.assert_array_equal(ref['p'][rows],actual)


def store(out,name,arrays,replay):
    path = out/(name+'.npz')
    if replay:
        with np.load(path,allow_pickle=False) as old:
            assert set(old)==set(arrays)
            for k,v in arrays.items():
                ref = old[k]
                assert ref.dtype==v.dtype and ref.shape==v.shape
                np.testing.assert_array_equal(ref,v)
    else:
        with path.open('xb') as file:
            np.savez(file,**arrays)
    return digest(path)


def calibration(data,pieces,device='cuda'):
    """Known-good and damaged paths for both transport and the event scorer."""
    bound = np.resize(np.array([0,1,127,255,256,4095,8191,8192,9999],dtype='<u2'),(2,64))
    np.testing.assert_array_equal(score.unpack14(score.pack14(bound)),bound)
    # Include every finite FP16 input in [-1,1] in both the even and odd lanes.
    with np.errstate(invalid='ignore'):
        values = np.arange(65536,dtype='<u2').view('<f2').astype('f4')
    values[~np.isfinite(values)|(np.abs(values)>1)] = 0
    values = values.reshape(-1,2,256)
    values = np.concatenate((values,values[...,::-1]))
    x = torch.tensor(values,device=device)
    packet = trit_wire.pack(x,'Hybrid')
    np.testing.assert_array_equal(packet,audit280.pack_reference(values,'Hybrid'))
    np.testing.assert_array_equal(trit_wire.fields(packet,'Hybrid'),audit280.digits(packet,'Hybrid'))
    np.testing.assert_array_equal(trit_wire.unpack(packet,'Hybrid',device).cpu().numpy(),
                                  audit280.unpack_reference(packet,'Hybrid'))
    parser = handoff_panel.Parser(pieces)
    clean,slot = data['event_ids'],data['event_slots']
    noun,verb = clean.copy(),clean.copy()
    rows = np.arange(len(clean))
    noun[rows,slot*16+8] = parser.actor[0]
    verb[rows,slot*16+5] = parser.actor[0]
    reversed_rows = clean[rows^1]
    flags = score.event_fields(np.stack([clean,reversed_rows,noun,verb]),slot,parser)
    assert flags[0,:,0].all() and flags[1,:,2].all() and not flags[1:,:,0].any()
    assert flags[2:,:,1].all() and flags[2,:,3].all() and not flags[3,:,3].any()


def preflight(out,cfg,files,data,pieces,f285):
    from test_subword_roundtrip import controls
    out.mkdir(parents=True,exist_ok=True)
    controls()
    calibration(data,pieces)
    for name,(path,archive) in files.items():
        model = Frozen(name,path,True)
        x,w = iterate(model,data['ids'],1)
        anchor(name,archive,x,w)
        donor = rotate(model,w[0],x[1])
        assert not np.array_equal(donor,x[1])
        if name=='Mean':
            handoff_anchor(f285,data,*iterate(model,data['event_ids'],1))
        del model
        print(name,'all first-pass roots and choices reproduced',flush=True)
    counts = dict(sources=2+len(files),rows=len(data['ids']),masks=len(data['names']),
                  events=len(data['event_ids'])//2,writers=len(files),wire=2,
                  erased=len(data['ids']),histories=8,parser=len(data['event_ids']),decision=5)
    cfg['observations'] = observations(SPEC,{k:(0,n) for k,n in counts.items()})
    write(out/'setup.json',cfg)


def main(mode,out,f257,f263,f280,f285,f289,f296,f298):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    cfg,files = source_files(mode,out,f257,f263,f280,f285,f289,f296,f298)
    data,pieces,groups,masks = panel_rows(f257,f285)
    cfg.update(panel={k:fingerprint(arr) for k,arr in data.items()},groups=masks)
    if mode=='preflight':
        return preflight(out,cfg,files,data,pieces,f285)
    old = load(out/'setup.json')
    assert old.pop('observations') and old==cfg
    check = mode=='verify'
    if not check:
        assert not list(out.glob('*.npz'))
    started = time.monotonic()
    raw = dict(panel=store(out,'panel',data,check))
    arms,timing,values = {},{},{}
    for name,(path,archive) in files.items():
        begin = time.monotonic()
        model = Frozen(name,path,check)
        x,w = iterate(model,data['ids'],score.TOTAL)
        anchor(name,archive,x,w)
        y,v = iterate(model,data['event_ids'],score.TOTAL)
        if name=='Mean':
            handoff_anchor(f285,data,y,v)
        donor = rotate(model,w[-1],x[-1])
        del model
        arrays = dict(x=x,wire=w,event=y,event_wire=v,donor=donor)
        report,measures,values[name] = score.evaluate(arrays,data,groups,pieces)
        raw[name] = store(out,name,{**arrays,**measures},check)
        arms[name] = report
        timing[name] = time.monotonic()-begin
        print(name,'first',report['passes']['1']['token'],'final',report['passes']['16']['token'],
              report['intervals']['damage'],report['decision'],'seconds',timing[name],flush=True)
        del x,w,y,v,arrays,measures
    effect = score.comparisons(values)
    timing['total'] = time.monotonic()-started
    result = dict(setup=digest(out/'setup.json'),raw=raw,writers=cfg['writers'],groups=masks,
                  include_edges=cfg['include_edges'],arms=arms,paired=effect,decision=arms['Mean']['decision'])
    if check:
        ref = load(out/'scores.json')
        assert ref.pop('seconds') and ref==result
        write(out/'replay-time.json',timing)
        write(out/'verified.json',load(out/'scores.json'))
    else:
        write(out/'scores.json',dict(**result,seconds=timing))
    print('F305',result['decision'],'seconds',timing['total'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==10
    main(sys.argv[1],*map(Path,sys.argv[2:]))
