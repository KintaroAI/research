"""F549. Repeat frozen readers on the independent F542 banks."""
from pathlib import Path
import sys

import numpy as np
import torch

import recsa_repeatread_data as data
import recsa_repeatread_stats as stats
import recsa_sharedprice_read as readers
from recsa_pointer_model import batch,read
from recsa_sharedprice import causal
from recsa_stream_read import future
from recsa_utility import save
from recsa_utility_data import archive
from subword_common import digest,load,write,observations

eq = np.testing.assert_array_equal
NAMES = (*readers.NAMES,'Count','Wrong')


def close(x,y):
    np.testing.assert_allclose(x,y,atol=2.e-11,rtol=0)


def deploy(models,count,a,name,ix=slice(None)):
    q,y,x,cos = data.old.given(a,ix)
    if name=='Wrong':
        x,cos = a['wrong'][ix],a['rotated'][ix]
        name = 'Pointer'
    elif name=='Count':
        models = (*models[:3],count,models[4])
        name = 'Pointer'
    return readers.run(models,name,q,y,x,cos,count=True)


def test_pair(a,ix,traces):
    two = traces['Two']
    eq(two['observed'],a['observed'][ix])
    eq(two['reference'],a['reference'][ix])
    eq(two['read'][:,0],a['recent'][ix])
    close(two['w'],a['prior'][ix])
    close(two['cost'],a['two'][ix])
    eq(traces['Three']['read'],traces['Shared']['read'])
    eq(traces['Three']['read'][:,0],a['recent'][ix])
    if 'Pointer' in traces:
        words = a['records'][ix].reshape(len(two['w']),256)
        hit = (words[:,None,:]==a['target'][ix,:,None]).sum(-1)
        eq(traces['Pointer']['copy']>0,hit>0)
        eq(traces['Count']['copy'],hit/256)


def qualify(cfg,paths,models,count,panels,prev,pilot):
    from test_recsa_repeatread import checks
    checks()
    q,y,p = pilot[:,224:320],pilot[:,320:],pilot[:,:128]
    baseline = future(models[0],q,y)
    gain = float((baseline-future(models[0],q,y,p)).mean())
    shifted = float((baseline-future(models[0],q,y,np.roll(p,1,axis=0))).mean())
    assert gain>=.02 and gain>shifted
    ix = np.r_[0:32,3072:3104]
    prev['wrong'],prev['rotated'] = data.shifted(paths[478])
    with np.load(paths[544]/'pred.npz') as packet:
        for k in NAMES:
            z = deploy(models,count,prev,k,ix)
            if k in readers.NAMES:
                old = archive(paths[546],k)
                for field,v in z.items():
                    eq(v,old[field][ix])
            if k in ('Pointer','Count','Wrong'):
                close(z['cost'],packet['Rare_'+k][ix])
                close(z['gate'],packet['Rare_'+k+'_gate'][ix])
    cache(models[0],panels['RareKeys'])
    print('Recovered both banks and historical copy controls.',flush=True)
    for name,a in panels.items():
        traces = {k:deploy(models,count,a,k,ix) for k in ('Three','Two','Shared','Pointer','Count')}
        test_pair(a,ix,traces)
        q,y,x,cos = data.old.given(a,ix)
        for k in ('Shared','Pointer'):
            causal(models,k,traces[k],q,y,x,cos)
            flip = readers.run(models,k,q,y,x[:,::-1].copy(),cos[:,::-1].copy())
            np.testing.assert_allclose(flip['cost'],traces[k]['cost'],atol=2.e-5,rtol=0)
        assert np.all((traces['Pointer']['gate']>=0)&(traces['Pointer']['gate']<=1))
        print('Confirmed F542 forecasts and prefix checks',name,flush=True)
    cfg['pilot'] = dict(supplied=gain,shuffled=shifted)
    cfg['observations'] = observations(data.SPEC,dict(archives=(0,len(paths)),stories=(0,3072),
        causal=(0,64),replay=(0,len(ix)),source=(0,len(pilot)),scoring=(0,len(ix)*2),
        pairing=(0,6),safety=(0,4)))


def cache(lm,a):
    # The CPU copy auditor gets the raw reader states. Neither model sees this cache.
    words = batch(dict(text=np.column_stack((a['query'][:3072],a['target'][:3072]))))['text']
    states,entropy,cost = zip(*(read(lm,t)[:3] for t in words.split(32)))
    # Match F258's device division before transport for bitwise equivalence.
    eq((-torch.cat(cost)/np.log(2.)).cpu().numpy(),a['recent'][:3072])
    return dict(hidden=torch.cat(states).cpu().numpy(),entropy=torch.cat(entropy).cpu().numpy())


def study(out,models,count,panels,verify):
    raw,report,gains = {},{},{}
    raw['audit'] = save(out/'audit.npz',cache(models[0],panels['RareKeys']),verify)
    for name,a in panels.items():
        traces = {}
        for k in NAMES:
            z = traces[k] = deploy(models,count,a,k)
            tag = name+'-'+k
            raw[tag] = save(out/(tag+'.npz'),z,verify)
            print('Replayed',name,k,flush=True)
        test_pair(a,slice(None),traces)
        controls = readers.controls(traces)
        tag = name+'-controls'
        raw[tag] = save(out/(tag+'.npz'),controls,verify)
        report[name],gains[name] = stats.measure(a,traces,controls)
    return dict(raw=raw,results=report,contrasts=stats.contrasts(gains),
                decision=report['RareKeys']['decision'])


@torch.no_grad()
def main(mode,out,root):
    cfg,paths,models,count,panels,prev,pilot = data.setup(root)
    cfg['work'] = {k:list(readers.WORK.get(k,(127,32))) for k in NAMES}
    out.mkdir(parents=True,exist_ok=True)
    path = out/'setup.json'
    if mode=='preflight':
        qualify(cfg,paths,models,count,panels,prev,pilot)
        assert data.frozen(models,count) == cfg['frozen']
        write(path,cfg)
        return
    old = load(path)
    assert all(old[k] == v for k,v in cfg.items()) and all(x['value']==0 for x in old['observations'])
    verify = mode=='verify'
    r = study(out,models,count,panels,verify)
    assert data.frozen(models,count) == cfg['frozen']
    r['setup'] = digest(path)
    if verify:
        assert r == load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),r)
    for name,t in r['results'].items():
        print(name,'Shared, Pointer, improvement',t['shared'],t['pointer'],t['improved'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
