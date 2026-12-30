"""F319. CPU audit of the F314 start, F291 channel and paired 64-ID outcomes."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

from audit257 import digest,load
import audit280
import audit291

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00307-subword-tight.json'
eq = np.testing.assert_array_equal


def bindings(out,f257,f263,f270,f291,f314):
    cfg,result = load(out/'setup.json'),load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    spec = load(SPEC)
    assert digest(SPEC)==cfg['spec_sha256'] and digest(SPEC.with_suffix('.md'))==spec['plan_sha256']
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    gates = spec['input']+spec['control']+spec['measurement']
    for g,o in zip(gates,cfg['observations'],strict=True):
        assert (g['group'],g['metric'])==(o['group'],o['metric'])
        assert g['op']=='==' and g['limit']==o['value']==0 and g['min_count']<=o['count']
    settings,prior = {},{}
    for n,path in ((257,f257),(263,f263),(270,f270),(291,f291),(314,f314)):
        assert cfg['f'+str(n)]==digest(path/'verified.json')
        r = prior[n] = load(path/'verified.json')
        assert r==load(path/'scores.json') and r['setup']==digest(path/'setup.json')
        setup = settings[n] = load(path/'setup.json')
        if n!=257:
            assert cfg['f257']==setup['f257']
        for key in ('f263','f270'):
            if key in setup:
                assert setup[key]==cfg[key]
    assert cfg['device']==settings[291]['device'] and '3090' in cfg['device']
    assert cfg['replayed'] is True
    assert settings[314]['f259']==settings[263]['f259']
    assert prior[314]['updates']['Eight']['steps']==30000
    for key,ext in [('raw','.npz'),('log','-updates.npz'),('weights','.pt')]:
        assert digest(f314/('Eight'+ext))==prior[314]['updates']['Eight'][key]
    for key,h in settings[257]['artifacts'].items():
        assert digest(f257/key)==h
    splits = prior[257]['splits']
    for key,info in splits.items():
        assert digest(f257/(key+'.bin'))==info['sha']
    starts = np.random.default_rng(2701).integers(0,splits['train']['tokens']-63,40000*32).reshape(-1,32)
    assert sha256(starts).hexdigest()==cfg['starts']==settings[291]['starts']
    ids = np.fromfile(f257/'report.bin',dtype='<u2')[768*np.arange(2048)[:,None]+np.arange(64)]
    audit280.controls(f263,f270,cfg,ids,starts)
    agreement = load(out/'agreement.json')
    assert set(agreement)==set(result['raw'])=={'FrozenLearned','Learned'}
    assert all(0<=v<=1e-5 for v in agreement.values())
    assert set(result['arms'])==set(result['frozen'])==set(result['updates'])=={'Learned'}
    return result,cfg,prior[291],ids,starts


def trace(folder,record,starts):
    info = record['updates']['Learned']
    audit280.check_steps(folder,'Learned',info,starts)
    assert info['raw']==record['raw']['Learned']
    assert np.isfinite(info['seconds']) and info['seconds']>0
    for val in info['history'].values():
        assert set(val)=={'acc','donor','leaf'} and all(0<=v<=1 for v in val.values())
    with np.load(folder/'Learned-updates.npz',allow_pickle=False) as f:
        log = f['log'].astype(float)
        assert log[:,:6].min()>=0 and log[:,1].min()>0
        assert -.002<=log[:,6].min()<=log[:,6].max()<=2.002
        np.testing.assert_allclose(log[:,0],log[:,2:6].mean(1)+log[:,6]/2,atol=1e-6,rtol=1e-6)


def codebook(path):
    # Read weights as CPU tensors only. No model is constructed.
    weights = torch.load(path,map_location='cpu',weights_only=True)
    assert all(torch.isfinite(x).all() for x in weights.values())
    table = weights['base.table.weight']
    assert table.shape==(14098,256)
    return table[10002:].numpy().reshape(4096,32,8).astype(float)


def check_rows(ids,r,table,summary):
    for k in ('root','received'):
        assert r[k].shape==(2048,1024) and r[k].dtype==np.uint8
        slots = r[k].view('<f2').reshape(-1,256).astype(float)
        assert np.isfinite(slots).all()
        np.testing.assert_allclose(np.linalg.norm(slots,axis=1),1.,atol=.001,rtol=0)
    assert r['wire'].shape==(2048,96) and r['wire'].dtype==np.uint8
    assert r['swapped'].shape==(2,2048,96)
    for key in ('pred','donor','leaf','unconstrained','replaced'):
        a = r[key]
        assert a.shape==((2,2048,64) if key=='replaced' else ids.shape)
        assert a.dtype==np.uint16 and a.max()<10000
    assert r['cost'].dtype==np.float64 and r['cost'].shape==ids.shape
    assert (r['cost'][ids!=r['pred']]>=1.-1e-8).all()
    np.testing.assert_allclose(r['table'],table/np.linalg.norm(table,axis=2,keepdims=True),
                               atol=1e-6,rtol=0)
    audit291.check_dictionary(r)
    eq(r['donor'],np.roll(r['pred'],1024,axis=0))
    # Identical 96-byte packets within a reader must give identical choices,
    # including repeated packets after swapping either slot.
    seen = {}
    for wire,answers in [(r['wire'],r['pred']),*zip(r['swapped'],r['replaced'],strict=True)]:
        for row,reply in zip(wire,answers,strict=True):
            assert seen.setdefault(bytes(row),bytes(reply))==bytes(reply)
    assert audit291.measure(ids,r,'Learned')==summary
    counts = 64-np.count_nonzero(ids!=r['pred'],axis=1)
    assert summary['acc']==counts.sum()/ids.size
    assert summary['exact']==(counts==64).mean()
    assert summary['unique']==len(set(map(bytes,r['wire']))) and summary['bytes']==96
    fields = audit291.unpack(r['wire']).reshape(2048,64)
    assert summary['constant']==int((fields.max(0)==fields.min(0)).sum())
    return counts


def paired(current,original,initial,saved):
    """F270 draws in batches, using integer counts until the last division."""
    cols = ('original','exact','initial')
    assert set(saved)==set(cols)
    exact = (current==64).astype(int)-(original==64)
    diff = np.column_stack((current-original,exact,current-initial))
    assert diff.shape==(2048,3)
    scale = 2048*np.array([64,1,64])
    rng = np.random.default_rng(2701)
    totals = np.empty((5000,3),dtype='i8')
    for group in np.split(totals,50):
        rows = rng.integers(2048,size=(100,2048),dtype=np.int32)
        group[:] = diff[rows].sum(1)
    bounds = np.percentile(totals,[2.5,97.5],axis=0)/scale
    point = diff.sum(0)/scale
    for j,k in enumerate(cols):
        assert saved[k]['delta']==point[j]
        np.testing.assert_allclose(saved[k]['ci95'],bounds[:,j],rtol=0,atol=1e-12)
    return bounds[0,0]>0


def audit(out,f257,f263,f270,f291,f314):
    result,cfg,original,ids,starts = bindings(out,f257,f263,f270,f291,f314)
    for path,item in ((f291,original),(out,result)):
        trace(path,item,starts)
    start = codebook(f314/'Eight.pt')
    # Both precursors started from F259 Mean. Text-only fits never update the
    # 4,096 reserved rows and AdamW excludes their tied embedding from decay.
    eq(start,codebook(f263/'Mean.pt'))
    with np.load(f314/'Eight.npz',allow_pickle=False) as f:
        eq(f['ids'],ids)
        prior = f['pred'][3,0]
    counts = {}
    for key,path,record,label,weights in (
        ('original',f291,original,'Learned',f291/'Learned.pt'),
        ('initial',out,result,'FrozenLearned',None),
        ('current',out,result,'Learned',out/'Learned.pt')):
        archive = path/(label+'.npz')
        assert digest(archive)==record['raw'][label]
        with np.load(archive,allow_pickle=False) as f:
            raw = dict(f)
        if weights is None:
            table,group = start,'frozen'
            assert .99<=cfg['match']==(prior==raw['unconstrained']).mean()
        else:
            table,group = codebook(weights),'arms'
            assert not np.array_equal(start,table)
        counts[key] = check_rows(ids,raw,table,record[group]['Learned'])
    improves = paired(counts['current'],counts['original'],counts['initial'],result['paired'])
    hits = int(counts['current'].sum())
    shuffled = int((ids==raw['donor']).sum())
    complete = result['arms']['Learned']['constant']==0
    success = improves and complete and 10*hits>=9*ids.size and 10*(hits-shuffled)>=3*ids.size
    assert result['decision']==('success' if success else 'negative')
    print('F319 CPU recount passed. Token, complete-passage and initial effects',result['paired'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    audit(*map(Path,sys.argv[1:]))
