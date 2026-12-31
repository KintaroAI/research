"""F456. Test true streaming attention against the same reader evaluated in batch."""
from pathlib import Path
import sys
import numpy as np
import torch
import recsa_distance as dist
import recsa_stream_checks as checks
from recsa_stream import rotations,sizes
from subword_common import HERE,digest,load,write,observations,stream

SPEC = HERE.parent/'tasks/00444-recsa-append.json'
MODULES = dist.MODULES+['recsa_stream','recsa_stream_checks','recsa_append','test_recsa_append','audit456']
TEST = (1024,4096,16384,65536)


def acceptable(kl,agreement,loss,tail):
    return kl<=.01 and agreement>=.97 and abs(loss)<=.01 and tail<=.5


def identities():
    assert acceptable(.01,.97,-.01,.5)
    assert not any(acceptable(*row) for row in [
            (.01001,1,0,0),(0,.969,0,0),(0,1,-.02,0),(0,1,.0,.501)])
    for n in TEST:
        assert sizes(n)[-1]<=64 and sum(sizes(n))<=8*n//7+len(sizes(n))
        assert sizes(n,False)==[n]


def windows(f257):
    n = TEST[-1]+1
    raw = stream(f257,'report')[:8*n]
    return torch.as_tensor(raw.astype('i8'),device='cuda').reshape(8,n)


def sources(spec,modules,*args):
    setup,panel,models = dist.sources(spec,modules,*args[:-1])
    saved = load(args[-1]/'verified.json')
    prev = load(args[-1]/'setup.json')
    assert saved==load(args[-1]/'scores.json') and saved['setup']==digest(args[-1]/'setup.json')
    assert all(setup['code'][k]==v for k,v in prev['code'].items())
    assert saved['raw']==digest(args[-1]/'predictions.npz')
    setup['f431'] = digest(args[-1]/'verified.json')
    return setup,panel,models


def qualify(panel,models,data,f257,f431):
    identities()
    diagnostics = dict(absolute=checks.synthetic(models['Learned'][1][0]))
    item = dist.prompt.make(panel,f257)
    orig = np.load(f431/'predictions.npz')
    for kind,(model,pools) in models.items():
        raw = dist.prompt.evaluate(model,item['ids'],item['q'],item['cue'],item['tgt'],pools)
        np.testing.assert_array_equal(raw['scores'],orig['Base_'+kind+'_scores'])
        diagnostics[kind] = checks.real(model,pools,data[:1])
    return dict(diagnostics=diagnostics,observations=observations(SPEC,dict(
        archives=(0,4),anchors=(0,2),carry=(0,4096),prefix=(0,2),counts=(0,4),verdict=(0,4))))


def moments(a,b,targets):
    p,q = [v.double().log_softmax(-1)/np.log(2) for v in (a,b)]
    kl = (p.exp2()*(p-q)).sum(-1)
    yes = p.argmax(-1)==q.argmax(-1)
    losses = torch.stack([-z.gather(2,targets[...,None]).squeeze(-1) for z in [p,q]],0)
    worst = int(kl.argmax())
    packed = dict(kl=kl,yes=yes,loss=losses,top=torch.stack([p.argmax(-1),q.argmax(-1)]),
                  worst=torch.stack([p[0,worst],q[0,worst]]),target=targets)
    return {k:v.cpu().numpy() for k,v in packed.items()}


def outcomes(model,pools,n,batch):
    model.rot = rotations(n,'cuda')
    table = []
    for row in batch.split(1):
        x = row[:,:n]
        a = checks.full_read(model,pools,x,256)
        b,cache = checks.replay(model,pools,x,256)
        table.append(moments(a,b,row[:,n-255:n+1]))
    values = {k:np.stack([item[k] for item in table]) for k in table[0]}
    assert all(np.isfinite(v).all() for v in values.values())
    delta = values['loss'][:,1]-values['loss'][:,0]
    kl,agreement = float(values['kl'].mean()),float(values['yes'].mean())
    loss,tail = float(delta.mean()),float(np.quantile(np.abs(delta),.99))
    record = dict(kl=kl,agreement=agreement,mean=loss,tail=tail,peak=float(np.abs(delta).max()),
                  full=float(values['loss'][:,0].mean()),stream=float(values['loss'][:,1].mean()),
                  highest_kl=float(values['kl'].max()),cache=cache,passed=acceptable(kl,agreement,loss,tail))
    return values,record


def main(mode,out,*args):
    setup,panel,models = sources(SPEC,MODULES,*args)
    data = windows(args[0])
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        setup.update(qualify(panel,models,data,args[0],args[-1]))
        write(out/'setup.json',setup)
        return
    gate = load(out/'setup.json')
    assert all(gate[k]==v for k,v in setup.items()) and all(o['value']==0 for o in gate['observations'])
    raw,report = {},{}
    for arm,(model,pools) in models.items():
        rows = {}
        for n in TEST:
            values,rows[str(n)] = outcomes(model,pools,n,data)
            raw.update({f'{arm}_{n}_{k}':v for k,v in values.items()})
            print(arm,n,rows[str(n)],flush=True)
        rows['decision'] = 'success' if all(v['passed'] for v in rows.values()) else 'negative'
        report[arm] = rows
    path = out/'outputs.npz'
    if mode=='verify':
        stored = dict(np.load(path))
        assert raw.keys()==stored.keys()
        for k,v in raw.items():
            np.testing.assert_array_equal(v,stored[k])
    else:
        assert mode=='run'
        np.savez(path,**raw)
    write(out/('verified.json' if mode=='verify' else 'scores.json'),dict(
        report,raw=digest(path),setup=digest(out/'setup.json')))
    print({k:v['decision'] for k,v in report.items()})


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
