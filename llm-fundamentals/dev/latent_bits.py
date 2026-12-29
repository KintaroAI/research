"""F192. Save a completed Ordered memory, then read its bytes with two frozen decoders."""
from pathlib import Path
import sys
import numpy as np
import torch

from crossed_graph import digest, write
import latent_message as sender
import latent_recipient as recipient
import search_routes as audit

SPEC = audit.HERE.parent/'tasks/00180-latent-bits.json'
LIMITS = {8:4., 4:3., 2:2., 1:1.6}
BITS = (32,16,8,4,2,1)


def pack(x, bits, table):
    assert x.shape[1] == 256 and np.isfinite(x).all()
    if bits >= 16:
        return x.astype('<f'+str(bits//8)).tobytes()
    loc, sd = table
    unit = ((x-loc)/sd/LIMITS[bits]+1) * (2**(bits-1))
    code = np.clip(np.floor(unit), 0, 2**bits-1).astype(np.uint8)
    # The earliest coordinate occupies the low bits of the first byte.
    grouped = code.reshape(-1, 8//bits)
    shifts = np.arange(0,8,bits,dtype=np.uint8)
    return np.bitwise_or.reduce(grouped << shifts, axis=1).tobytes()


def read(payload, bits, table):
    if len(payload) % (32*bits):
        raise ValueError('incomplete message')
    if bits >= 16:
        return np.frombuffer(payload, '<f'+str(bits//8)).reshape(-1,256).astype('f4')
    raw = np.frombuffer(payload,'u1')
    shifts = np.arange(0,8,bits,dtype=np.uint8)
    code = ((raw[:,None] >> shifts) & (2**bits-1)).reshape(-1,256).astype('f4')
    loc,sd = table
    return loc + sd * ((code+.5)/(2**(bits-1))-1) * LIMITS[bits]


def reference(payload,bits,table):
    import struct
    if bits >= 16:
        fmt = '<'+('e' if bits==16 else 'f')
        return np.array([v[0] for v in struct.iter_unpack(fmt,payload)]).reshape(-1,256)
    binary = np.unpackbits(np.frombuffer(payload,'u1'), bitorder='little')
    index = binary.reshape(-1,bits) @ (2**np.arange(bits))
    z = (2*index+1-2**bits) * (LIMITS[bits]/(2**bits))
    return table[0]+table[1]*z.reshape(-1,256)


def source(cache,archive,prior,trained):
    info,old = sender.bind(cache,archive)
    assert digest(SPEC.with_suffix('.md')) == audit.load(SPEC)['plan_sha256']
    info.update(spec_sha256=digest(SPEC), driver=digest(Path(__file__)),
                recipient=digest(Path(recipient.__file__)), inputs=[])
    for root in (prior,trained):
        record = audit.load(root/'verified.json')
        assert record['decision']=='success' and record['setup']==digest(root/'setup.json')
        assert record['results']['Ordered']['weights']==digest(root/'Ordered.pt')
        info['inputs'].append(digest(root/'verified.json'))
    assert digest(trained/'Ordered.npz')==record['results']['Ordered']['scores']
    data, unseen = recipient.streams(cache)
    gold = data[2].cpu().numpy().reshape(-1,8)
    with np.load(trained/'Ordered.npz') as check:
        assert np.array_equal(check['gold'],gold) and np.array_equal(check['unseen'],unseen)
        target = check['normal']
    src = audit.frozen(archive, sender.SEED)
    enc,state = sender.load(prior/'Ordered.pt')
    enc.requires_grad_(False)
    m = recipient.init()
    m.load_state_dict(torch.load(trained/'Ordered.pt', weights_only=True,map_location='cpu')['weights'])
    m = m.cuda().eval().requires_grad_(False)
    def create(x):
        states = ((sender.states(src,x)-state['mu'])/state['scale']).view(-1,8,256)
        return states, torch.cat([enc.encode(c) for c in states.split(1024)]).cpu().numpy()
    _,cal = create(old[0][:1])
    table = np.stack([cal.mean(0),cal.std(0)]).astype('<f4')
    assert table.shape==(2,256) and (table[1]>0).all()
    groups,msg = create(data[2])
    return info,enc,m,groups,msg,table,gold,unseen,target


def preflight(m,enc,msg,table,target):
    effects,isolation = [],[]
    x = torch.from_numpy(msg).cuda()
    pred = torch.cat([m(g).argmax(-1) for g in x.split(1024)])
    assert np.array_equal(pred.cpu().numpy(),target)
    for bits in BITS:
        for fixture in (msg[:32], np.linspace(-9,9,4096,dtype='f4').reshape(-1,256)):
            binary = pack(fixture,bits,table)
            assert len(binary)==len(fixture)*32*bits
            restored = read(binary,bits,table)
            np.testing.assert_allclose(restored, reference(binary,bits,table),rtol=1e-5,atol=2e-6)
            if bits==32:
                np.testing.assert_array_equal(restored,fixture)
        y = torch.from_numpy(read(pack(msg[:64],bits,table),bits,table)).cuda()
        for reader in (m,enc.decoder):
            a,b = reader(y),reader(y.roll(1,0))
            effects.append(float(abs(a-b).max()))
            isolation.append(float(abs(a-b.roll(-1,0)).max()))
    obs = [(0,16384),(0,6),(min(effects),6),(max(isolation),6),(0,6)]
    print('admission',obs)
    spec = audit.load(SPEC)
    return [dict(metric=g['metric'], group=g['group'], value=float(v), count=n)
            for g,(v,n) in zip(spec['input']+spec['control']+spec['measurement'],obs,strict=True)]


def measure(enc,m,groups,x,gold,unseen):
    decoded,pred = [],[]
    for batch in torch.from_numpy(x).cuda().split(1024):
        z = m(batch)
        assert z.isfinite().all()
        pred.append(z.argmax(-1).byte())
        decoded.append(enc.decoder(batch))
    err = (groups-torch.cat(decoded)).square().mean((1,2))
    base = groups.square().mean((1,2))
    assert err.isfinite().all()
    losses = torch.stack((err,base),1).cpu().numpy().astype(float)
    pred = torch.cat(pred).cpu().numpy()
    stats = {}
    for split,mask in [('all',np.ones_like(unseen)), ('unseen',unseen), ('seen',~unseen)]:
        a,b = losses[mask].mean(0)
        stats[split] = dict(recipient.accuracy(pred[mask], gold[mask]),relative=float(a/b),
                            shifted=recipient.accuracy(np.roll(pred,1,axis=0)[mask],gold[mask]))
    return stats,pred,losses


def qualifies(stats,ref):
    return (stats['unseen']['byte'] >= ref['unseen']['byte']-.02
            and stats['unseen']['exact'] >= ref['unseen']['exact']-.05
            and stats['all']['relative'] <= 1.25*ref['all']['relative'])


@torch.no_grad()
def main(mode,out,cache,archive,prior,trained):
    if not __debug__:
        raise RuntimeError('Keep assertions on')
    torch.use_deterministic_algorithms(True)
    info,enc,m,groups,msg,table,gold,unseen,target = source(cache,archive,prior,trained)
    gate = out/'setup.json'
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        write(gate,dict(info, observations=preflight(m,enc,msg,table,target)))
        return
    assert mode in ('run','verify') and all(audit.load(gate)[k]==v for k,v in info.items())
    verify = mode=='verify'
    meta = out/'table.bin'
    if not verify:
        meta.write_bytes(table.tobytes())
    assert meta.stat().st_size==2048
    shared = np.fromfile(meta,dtype='<f4').reshape(2,256)
    np.testing.assert_array_equal(shared,table)
    results = {}
    for bits in BITS:
        path = out/f'{bits}.bin'
        raw = pack(msg,bits,table)
        if not verify:
            path.write_bytes(raw)
        stored = path.read_bytes()
        assert raw==stored and len(stored)==len(msg)*bits*32
        x = read(stored,bits,shared)
        np.testing.assert_allclose(x[:16],reference(stored[:16*bits*32],bits,shared),rtol=1e-5,atol=2e-6)
        stats,pred,losses = measure(enc,m,groups,x,gold,unseen)
        if bits==32:
            np.testing.assert_array_equal(pred,target)
            ref = stats
        p = out/f'{bits}.npz'
        if not verify:
            np.savez(p,pred=pred,losses=losses,gold=gold,unseen=unseen)
        with np.load(p) as saved:
            for k,v in dict(pred=pred,losses=losses,gold=gold,unseen=unseen).items():
                np.testing.assert_array_equal(saved[k],v)
        results[str(bits)] = dict(stats, size=len(stored)//len(msg),payload=digest(path),
                                  rows=digest(p),passes=qualifies(stats,ref))
        print(bits,stats['unseen']['byte'],stats['unseen']['exact'],stats['all']['relative'],qualifies(stats,ref))
    smallest = min(v['size'] for v in results.values() if v['passes'])
    obj = dict(setup=digest(gate),table=digest(meta),results=results,smallest=smallest,
               decision='success' if smallest<=128 else 'negative')
    if verify:
        assert obj==audit.load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),obj)
    print(mode,obj['decision'])


if __name__=='__main__':
    main(sys.argv[1], *map(Path,sys.argv[2:]))
