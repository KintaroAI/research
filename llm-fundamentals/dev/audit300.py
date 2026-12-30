"""F300. CPU replay from bytes with the independently fitted F297 dual system."""
from pathlib import Path
import sys
import numpy as np
import audit297 as dual
from audit257 import digest,load
from audit285 import close,confidence,grouped

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00288-subword-unfold.json'


def as_float(packet):
    assert packet.dtype==np.uint8 and packet.shape==(len(packet),1024)
    return packet.view('<f2').astype('f8')


def check(out,f257,f263,f285,f297):
    m = load(out/'setup.json')
    r = load(out/'verified.json')
    assert r==load(out/'scores.json') and digest(out/'setup.json')==r['setup']
    spec = load(SPEC)
    assert digest(SPEC)==m['spec_sha256'] and digest(SPEC.with_suffix('.md'))==spec['plan_sha256']
    for gate,obs in zip(spec['input']+spec['control']+spec['measurement'],m['observations'],strict=True):
        assert obs['group']==gate['group'] and obs['metric']==gate['metric']
        assert obs['count']>=gate['min_count'] and obs['value']==gate['limit']==0
    for k,h in m['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for n,path in [(257,f257),(263,f263),(285,f285),(297,f297)]:
        assert digest(path/'verified.json')==m['f'+str(n)]
    for k,h in r['raw'].items():
        assert digest(out/(k+'.npz'))==h
    a,keys = [dict(np.load(f285/f)) for f in ('panel.npz','keys-F263.npz')]
    fit,bank,ref = [dict(np.load(f297/f)) for f in ('fit.npz','keys-F263.npz','scores-F263.npz')]
    wire,delta,votes = [dict(np.load(out/f)) for f in ('wire.npz','margins.npz','votes.npz')]
    for k,index in [('Direct',0),('Isolated',1),('Transfer',2)]:
        np.testing.assert_array_equal(votes[k],ref['credit'][0,index,9:18])
    truth,guess = [as_float(wire[k]).reshape(-1,4,512) for k in ('Stored','Expanded')]
    norm = lambda x: np.linalg.norm(x,axis=-1)
    cosine = np.einsum('ijk,ijk->ij',truth,guess)/(norm(truth)*norm(guess))
    idx = np.arange(len(truth)),a['positions']
    hit = (wire['decoded']==a['p']).reshape(-1,4,16)[idx]
    close([cosine.mean(),cosine[idx].mean(),hit.mean(),hit.all(1).mean()],
          [r['fidelity'][k] for k in ('cosine','event_cosine','token','exact')])
    for h in range(8):
        rows = np.flatnonzero(a['cells'][:,1]==h)
        qi,pi = a['qi'][rows],a['pi'][rows]
        oq,op = a['oq'][rows],a['op'][rows]
        g = a['cells'][rows,2:4]
        query, = dual.fitted_projection(as_float(bank['q']),fit['qmeta'],fit['shuffles'][:,0],
                                          h,[(as_float(keys['q']),qi)])
        for k in ('Expanded','Stored','Retyped'):
            children = as_float(wire[k]).reshape(-1,4,512)
            projections = dual.fitted_projection(as_float(bank['e']),fit['emeta'],fit['shuffles'][:,2],
                                                   h,[(children[:,i],pi) for i in range(4)])
            parts = [dual.gap(dual.compatibility(query,v,g)[0][9:18],oq,op) for v in projections]
            np.testing.assert_allclose(sum(parts),delta[k][:,rows],rtol=1e-8,atol=1e-8)
            if k=='Expanded':
                result = np.stack([parts[j][:,i] for i,j in enumerate(a['cells'][rows,4])],axis=1)
                np.testing.assert_allclose(result,delta['Located'][:,rows],rtol=1e-8,atol=1e-8)
    weights = dual.draws()
    for k,v in votes.items():
        if k in delta:
            np.testing.assert_array_equal(v,dual.votes(delta[k]))
        data = v.astype(float)/2
        z = r['scores'][k]
        rows = data[0].mean((1,2))
        confidence(weights,rows,z)
        grouped(rows,z)
        close(data[0].mean((0,2)),[z['forward'],z['backward']])
        close(data[1:].mean((1,2,3)).max(),z['damaged_max'])
        if k!='Expanded':
            diff = (votes['Expanded'][0]/2-data[0]).mean((1,2))
            confidence(weights,diff,r['paired'][k])
            confidence(weights,diff[a['cells'][:,4]%2==1],r['held'][k])
    z = r['scores']['Expanded']
    ok = (z['estimate']>=.8 and min(z['position']+[z['forward'],z['backward'],z['same'],z['opposite']])>=.75
          and z['estimate']-z['damaged_max']>=.05
          and min(r['paired'][k]['ci95'][0] for k in ('Direct','Transfer'))>0)
    assert ok==all(r['checks'].values())==(r['decision']=='success')
    assert r['secondary']==(min(z['forward'],z['backward'])>.5 and r['held']['Direct']['ci95'][0]>0)
    print('Independent F300 replay passed',r['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==6
    check(*map(Path,sys.argv[1:]))
