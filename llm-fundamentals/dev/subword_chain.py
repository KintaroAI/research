"""F449. Feed several F440 messages to the unchanged independent listener."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import chain_score as test
import courier_model as net
import listener_adapter as bridge
import subword_courier as prior
from courier_score import both
from listener_score import bits
from subword_common import HERE, bind, digest, fingerprint, load, observations, stream, write
from subword_countwords import store
from subword_listener import gpu

SPEC = HERE.parent/'tasks/00437-subword-chain.json'
MODULES = prior.MODULES+['subword_chain','chain_score','test_subword_chain','audit449']
eq = np.testing.assert_array_equal


def sources(root):
    before,p,models,packet,_,_ = prior.sources(root)
    cfg = bind(p,SPEC,MODULES)
    q = root/'exp_00440/001_courier'
    old = load(q/'setup.json')
    s = load(q/'verified.json')
    assert s==load(q/'scores.json') and s['setup']==digest(q/'setup.json')
    assert s['decision']=='success' and all(old[k]==v for k,v in before.items())
    for k,h in s['raw'].items():
        assert digest(q/(k+'.npz'))==h
    assert old['packet']==digest(q/'inputs.npz')
    with np.load(q/'inputs.npz') as z:
        for k,v in packet.items():
            eq(v,z[k],strict=True)
        sample = prior.train.data(stream(p,'train'),z['listener'][:4096])
    heads,senders = {},{}
    for k,meta in s['training'].items():
        path = q/(k+'.pt')
        assert digest(path)==meta['weights'] and meta['setup']==s['setup']
        lm = models[k[0]]
        model = net.fresh(k[1:],lm,meta['rms_or_scale'])
        model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        model.eval().requires_grad_(False)
        assert bridge.state(model)==meta['final']
        if k.startswith('A'):
            senders[k[1:]] = model.writer
        else:
            heads[k[1:]] = model
    factors = {}
    for name in test.READERS:
        factors[name] = net.calibration(name,models,senders.get(name),sample)
        assert factors[name]==s['transmit'][name]['factor']
    with np.load(root/'exp_00348/001_gap/panel.npz') as z:
        rows = dict(base=z['windows'][z['arrival'].ravel()[512:],32:120])
    with np.load(root/'exp_00430/001_trust/records.npz') as z:
        rows['other'] = z['text'][:,:88]
    letters = np.array([any(65<=n<=90 or 97<=n<=122 for n in bytes.fromhex(v))
                        for v in load(p/'pieces.json')])
    freq = np.asarray(load(p/'verified.json')['splits']['train']['frequencies'])
    markers = {}
    for name,r in rows.items():
        eq(r[:,48:],packet[name],strict=True)
        m = markers[name] = test.masks(r,letters,freq)
        counts = len(r),m['early'].sum(),m['early'].any(1).sum(),m['new'].sum()
        expected = (8192,1711,1463,28254) if name=='base' else (4096,701,621,14590)
        assert counts==expected and r.shape==(expected[0],88)
        assert not (m['early']&m['new']).any()
    cfg.update(f440=digest(q/'verified.json'),models=before['models'],scales=factors,
               rows={k:fingerprint(r) for k,r in rows.items()},
               senders={k:bridge.state(a) for k,a in senders.items()},
               receivers={k:bridge.state(a) for k,a in heads.items()})
    return cfg,q,models,senders,heads,rows,markers


def corrupt(x,count):
    """Replace the bodies of old blocks. Keep every literal and the most recent block."""
    assert count in (2,3) and x.size(1)==64 and x.ndim==2
    part = x.reshape(len(x),4,16)
    y = part.clone()
    y[:,:count,:15] = part[:,:count,:15].roll(len(x)//2,0)
    assert torch.equal(y[:,:,15],part[:,:,15]) and torch.equal(y[:,count:],part[:,count:])
    return y.reshape_as(x)


def displace(table):
    assert table.shape[1:]==(2,256)
    altered = table.clone()
    altered[:,0] = table[:,0].roll(len(table)//2,0)
    assert torch.equal(altered[:,1],table[:,1])
    return altered


def query(lm,prefix,y):
    r = bridge.score(lm,prefix,y)
    return {'direct_'+k:v for k,v in r.items()},bits(r)


def causal(lm,prefix,targets):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        a = bridge.predict(lm,prefix,targets)
        b = bridge.predict(lm,prefix,(targets+187)%10000)
        assert torch.equal(a[:,0],b[:,0]) and (a[:,1]!=b[:,1]).any(1).all()


def raw_tests(lm,rows,marks,save):
    src,targets = rows[:,:64],rows[:,64:]
    prices = {}
    for size in (8,16,22,32,64):
        k = 'Raw'+str(size)
        rec,prices[k] = query(lm,lm.table(src[:,-size:]),targets)
        save(k,rec)
    for count in (2,3):
        k = 'RawSwap'+str(count)
        rec,prices[k] = query(lm,lm.table(corrupt(src,count)),targets)
        save(k,rec)
    causal(lm,lm.table(src[:256]),targets[:256,:8])
    return prices,test.qualify(prices,marks['early'])


def soft(listener,table):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return torch.cat([listener.predict(v) for v in table.split(256)])


def recover(lm,listener,table):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return torch.cat([listener.restore(lm,v[:,0]).argmax(2)
                          for v in table.split(128)]).cpu().numpy().astype('<u2')


def combine(blocks,broken,tail):
    yield '2',torch.cat(blocks[2:],1)
    yield '4',torch.cat(blocks,1)
    for n in (2,3):
        yield 'Swap'+str(n),torch.cat(broken[:n]+blocks[n:],1)
    yield 'Mixed',torch.cat([*blocks[:3],tail],1)
    yield 'MixedSwap',torch.cat([*broken,tail],1)


def reader(name,method,rows,packet,lm,listener,q,preflight,prices,save):
    table = packet[-1]
    prefix = soft(listener,table)
    item = method+'1'
    y = rows[:,64:]
    record,prices[item] = query(lm,prefix,y)
    newest = recover(lm,listener,table)
    with np.load(q/('B'+method+name+'.npz')) as z:
        for label,v in record.items():
            eq(v,z[label],strict=True)
        eq(newest,z['restore'],strict=True)
    save(item,record)
    read = [recover(lm,listener,w) for w in packet[:3]]+[newest]
    predictions = np.stack(read,axis=1)
    accuracy = (predictions==rows[:,:64].cpu().numpy().reshape(len(rows),4,16)[:,:,:15]).mean((0,2))
    if method=='Joint':
        assert min(accuracy[:3])>.70
    save(method+'Read',dict(restore=predictions))
    causal(lm,prefix[:256],y[:256,:8])
    if not preflight:
        blocks = [soft(listener,v) for v in packet[:3]]+[prefix]
        broken = [soft(listener,displace(v)) for v in packet[:3]]
        for suffix,context in combine(blocks,broken,lm.table(rows[:,48:64])):
            item = method+suffix
            causal(lm,context[:256],y[:256,:8])
            rec,prices[item] = query(lm,context,y)
            save(item,rec)
    return accuracy.tolist()


@torch.no_grad()
def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    cfg,q,models,senders,heads,datasets,markers = sources(root)
    lm = models['B']
    setup = out/'setup.json'
    preflight,verify = mode=='preflight', mode=='verify'
    if not preflight:
        previous = load(setup)
        assert previous.pop('observations') and previous.pop('qualified') and previous==cfg
    test.checks()
    raw,outcomes,qual = {},{},{}
    for key,data in datasets.items():
        def save(arm,rec):
            if not preflight:
                raw[key+arm] = store(out,key+arm,rec,verify)[0]
        marks = markers[key]
        save('Rows',dict(rows=data,**marks))
        rows = gpu(data.astype('i8'))
        prices,effects = raw_tests(lm,rows,marks,save)
        qual[key] = dict(effects=effects,ordered={})
        print(key,'full history over recent, early and displaced',effects)
        for method in test.READERS:
            blocks = [net.pack(method,models,senders.get(method),block,cfg['scales'][method])
                      for block in rows[:,:64].split(16,dim=1)]
            for position,wire in enumerate(blocks):
                assert torch.equal(wire[:,1],lm.table(rows[:,position*16+15]).half())
                if position<3:
                    wrong = displace(wire)
                    assert (wrong[:,0]!=wire[:,0]).any(1).all()
            checks = reader(key,method,rows,blocks,lm,heads[method],q,preflight,prices,save)
            qual[key]['ordered'][method] = checks
            print(key,method,'ordered',checks)
        if not preflight:
            outcomes[key] = test.assess(prices,marks)
            print(key,'decisions',outcomes[key]['primary'],outcomes[key]['mixed'])
    prior.immutable(models,cfg)
    for bucket,stamp in ((heads,'receivers'),(senders,'senders')):
        assert all(bridge.state(v)==cfg[stamp][k] for k,v in bucket.items())
        assert all(not p.requires_grad and p.grad is None for v in bucket.values() for p in v.parameters())
    if preflight:
        cfg['qualified'] = qual
        counts = dict(stories=12288,spans=36864,early=2412,new=42844,replay=10,
                      ordered=6,language=2,first=256,gates=3,denominators=6144)
        cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})
        return write(setup,cfg)
    assert qual==load(setup)['qualified']
    def paired(category):
        return {k:both(v,outcomes['other'][category][k])
                for k,v in outcomes['base'][category].items()}
    combined = paired('primary')
    s = dict(setup=digest(setup),decision=combined['Joint'],primary=combined,
             mixed=paired('mixed'),reports=outcomes,raw=raw)
    if verify:
        assert s==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),s)
    print('Primary',combined,'mixed',s['mixed'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
