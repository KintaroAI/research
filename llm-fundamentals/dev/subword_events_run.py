"""F260. Frozen message geometry under literal actor reversals."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from subword_codec import ARMS, BATCH, Codec, payload, restore
from subword_common import HERE, bind, digest, load, observations, write
from subword_slots import panel
import subword_events as events

SPEC = HERE.parent/'tasks/00248-subword-events.json'


def passed(arm):
    for name in ('same_order','opposite_order'):
        group = arm['retrieval'][name]
        if (group['half_credit']['estimate']<.60 or group['half_credit']['ci95'][0]<=.50
                or group['near_minus_far']['ci95'][0]<=0):
            return False
    return True


def bindings(f257,f259,cache):
    setup = bind(f257,SPEC,['subword_slots','subword_codec','subword_events','test_subword_events',
                             'subword_events_run','audit259','audit260'])
    assert '3090' in setup['device']
    prior = load(f259/'verified.json')
    assert prior==load(f259/'scores.json') and prior['setup']==digest(f259/'setup.json')
    for module,sha in load(f259/'setup.json')['code'].items():
        assert digest(HERE/(module+'.py'))==sha
    assert setup['f257']==load(f259/'setup.json')['f257']
    setup.update(f259=digest(f259/'verified.json'),
                 weights={name:digest(f259/(name+'.pt')) for name in ARMS})
    for name in ARMS:
        assert setup['weights'][name]==prior['updates'][name]['weights']
    panels = events.build(f257,cache)
    setup['panels'] = {k:v.audit for k,v in panels.items()}
    assert panels['report'].audit['strings']==4216
    return setup,panels


def frozen(f259,name):
    model = Codec(name)
    model.load_state_dict(torch.load(f259/(name+'.pt'),map_location='cpu',weights_only=True))
    return model.eval().cuda()


def padded(x):
    z = x.reshape(-1,8)
    return np.pad(z,((0,-len(z)%BATCH),(0,0)))


@torch.no_grad()
def send(model,x):
    ids = torch.as_tensor(padded(x),device='cuda')
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
        msg = torch.cat([model.encode(b) for b in ids.split(BATCH)])
    wire = payload(msg[:x.size//8].cpu().numpy())
    assert torch.equal(restore(wire,ids.device),msg[:len(wire)])
    return wire


@torch.no_grad()
def read(model,wire):
    raw = np.pad(wire,((0,-len(wire)%BATCH),(0,0)))
    msg = restore(raw,'cuda')
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
        pred = torch.cat([model.decode(b).argmax(-1) for b in msg.split(BATCH)])
        values = model.values(msg)
    return values[:len(wire)].cpu().numpy(),pred[:len(wire)].cpu().numpy()


def preflight(out,setup,panels,f259):
    setup['controls'] = {k:events.qualify(p) for k,p in panels.items()}
    for name in ARMS:
        model = frozen(f259,name)
        ids = panels['pilot'].ids.copy()
        wire = send(model,ids)
        v,y = read(model,wire)
        ids.fill(0)
        send(model,ids)
        for a,b in zip((v,y),read(model,wire),strict=True):
            assert np.array_equal(a,b)
        mixed = np.roll(wire,7,axis=0)
        for a,b in zip((v,y),read(model,mixed),strict=True):
            assert np.array_equal(np.roll(a,7,axis=0),b)
    counts = dict(overlap=4216,tokens=4216,bindings=3,oracle=2,lexical=2,invalid=2,
                  isolated=3,substitute=3,wire=3)
    setup['observations'] = observations(SPEC,{k:(0,n) for k,n in counts.items()})
    write(out/'setup.json',setup)
    print(setup['panels']['report'])


def collect(model,events_panel,val,prior=None):
    shape = events_panel.ids.shape[:-1]
    v = restore(send(model,val),'cuda')
    with torch.no_grad():
        center = model.values(v).cpu().numpy().mean(axis=0,dtype='f8')
    wire = send(model,events_panel.ids)
    if prior is not None:
        assert np.array_equal(wire,prior['wire'])
        wire = prior['wire']
    z,y = read(model,wire)
    values = restore(wire,'cpu')
    codes = values.numpy().reshape(*shape,2) if values.ndim==2 else np.empty(0,'i8')
    raw = dict(wire=wire,center=center,codes=codes,
               decoded=y.reshape(*shape,8),vectors=z.reshape(*shape,2,-1))
    if prior is not None:
        for k,x in raw.items():
            assert np.array_equal(x,prior[k]), k
    return raw


def score(panel,raw):
    codes = raw['codes']
    return events.score(panel,raw['vectors'],raw['decoded'],center=raw['center'],
                        codes=codes if codes.size else None)


def main(mode,out,f257,f259,cache):
    setup,panels = bindings(f257,f259,cache)
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        return preflight(out,setup,panels,f259)
    old = load(out/'setup.json')
    assert old.pop('observations') and old.pop('controls') and old==setup
    assert mode in ('run','verify')
    arms,files = {},{}
    val = panel(f257,'validation')
    for name in ARMS:
        path = out/(name+'.npz')
        prior = dict(np.load(path)) if mode=='verify' else None
        raw = collect(frozen(f259,name),panels['report'],val,prior)
        if mode=='run':
            assert not path.exists()
            np.savez(path,**raw)
        files[name] = digest(path)
        result = arms[name] = score(panels['report'],raw)
        print(name,result['direct']['event'],result['retrieval']['opposite_order'])
    answer = 'success' if any(map(passed,arms.values())) else 'negative'
    data = dict(arms=arms,raw=files,decision=answer,setup=digest(out/'setup.json'))
    if mode=='run':
        write(out/'scores.json',data)
    else:
        assert data==load(out/'scores.json')
        write(out/'verified.json',data)
    print(answer)


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
