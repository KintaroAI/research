"""F464. Compare compact BF16 keys with F456 precision in streaming inference."""
from pathlib import Path
import sys
import numpy as np
import torch
import recsa_append as before
import recsa_round as task
from subword_common import HERE,digest,load,write,observations

SPEC = HERE.parent/'tasks/00452-recsa-compact.json'
MODULES = before.MODULES+['recsa_round','recsa_compact','test_recsa_compact','audit464']


def verdict(row):
    quality = before.acceptable(row['kl'],row['agreement'],row['mean'],row['tail'])
    return dict(passed=quality and row['ratio']<=1.15,routing=row['same']['count']>=2048*.90)


def limits():
    a = dict(kl=.01,agreement=.97,mean=-.01,tail=.5,ratio=1.15,same={'count':1844})
    assert all(verdict(a).values())
    for update in [dict(kl=.01001),dict(ratio=1.16),dict(same={'count':1843})]:
        assert not all(verdict(dict(a,**update)).values())
    for n in before.TEST:
        assert sum(task.sizes(n))*4*1024<=1.15*n*4096


def qualify(reader,data,old):
    limits()
    task.examples(reader[1][0])
    x = data[:1,:1024]
    for compact in (True,False):
        z,path,_ = task.replay(reader,x,compact,fill=19.)
        raw,_,_ = task.replay(reader,x,compact,track=False,fill=-12.)
        assert torch.equal(z,raw)
        assert path.shape==(256,4,4,2,8)
        if not compact:
            orig,_ = before.checks.replay(*reader,x,256)
            assert torch.equal(orig,z)
            record = before.moments(z,z,data[:1,769:1025])
            np.testing.assert_array_equal(record['loss'][0],old['Learned_1024_loss'][0,1])
    return observations(SPEC,dict(archive=(0,4),stream=(0,2),carries=(0,2),
                                  future=(0,2),volume=(0,4),thresholds=(0,4)))


def main(mode,out,*args):
    setup,_,models = before.sources(SPEC,MODULES,*args[:-1])
    f456 = args[-1]
    prior = load(f456/'setup.json')
    report = load(f456/'verified.json')
    assert all(setup['code'][k]==v for k,v in prior['code'].items())
    assert report==load(f456/'scores.json') and report['setup']==digest(f456/'setup.json')
    assert report['raw']==digest(f456/'outputs.npz') and report['Learned']['decision']=='success'
    assert all(report['Learned'][str(n)]['passed'] for n in before.TEST)
    setup['f456'] = digest(f456/'verified.json')
    old = np.load(f456/'outputs.npz')
    reader = models['Learned']
    data = before.windows(args[0])
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        setup['observations'] = qualify(reader,data,old)
        write(out/'setup.json',setup)
        print('Identical F456 baseline, carries, route logs and future isolation passed.')
        return
    gate = load(out/'setup.json')
    assert all(gate[k]==v for k,v in setup.items()) and all(o['value']==0 for o in gate['observations'])
    table,archive = {},{}
    for n in before.TEST:
        rows = []
        for window in data.split(1):
            full,p,_ = task.replay(reader,window[:,:n],False)
            small,q,storage = task.replay(reader,window[:,:n],True)
            m = before.moments(full,small,window[:,n-255:n+1])
            rows.append(dict(m,paths=torch.stack([p,q]).cpu().numpy()))
        raw = {k:np.stack([a[k] for a in rows]) for k in rows[0]}
        assert all(np.isfinite(a).all() for a in raw.values())
        for k in ('loss','top'):
            np.testing.assert_array_equal(raw[k][:,0],old[f'Learned_{n}_{k}'][:,1])
        archive.update({f'{n}_{k}':x for k,x in raw.items()})
        row = task.measures(raw,storage,report['Dense'][str(n)]['cache']['bytes'])
        table[str(n)] = dict(row,**verdict(row))
        print(mode,n,table[str(n)],flush=True)
    path = out/'outputs.npz'
    if mode=='verify':
        saved = np.load(path)
        assert set(saved.files)==set(archive)
        for k,v in archive.items():
            np.testing.assert_array_equal(saved[k],v)
    else:
        assert mode=='run'
        np.savez(path,**archive)
    def grade(field):
        return 'success' if all(r[field] for r in table.values()) else 'negative'
    results = dict(decision=grade('passed'),routing=grade('routing'),table=table,
                   setup=digest(out/'setup.json'),raw=digest(path))
    write(out/('verified.json' if mode=='verify' else 'scores.json'),results)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
