"""F387 CPU audit of the frozen dependencies, interventions, answer changes and gate."""
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load
import audit381 as prior

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00375-subword-sidecue.json'
STEPS = 16384
COUNT = 1048576
N = 8192
eq = np.testing.assert_array_equal


def schedules():
    rnd = np.random.default_rng(3872)
    sequence = np.tile(np.arange(COUNT),(4,1))
    for row in sequence:
        rnd.shuffle(row)
    x = np.arange(1,STEPS+1)
    f = np.pi*(x-500)/(STEPS-500)
    lr = .0005*np.where(x<=500,x/500,.1+.9*(1+np.cos(f))/2)
    return prior.sha(sequence),lr.astype('f4')


def inputs(out,f257,f348,f357,f381):
    cfg = load(out/'setup.json')
    assert digest(SPEC)==cfg['spec_sha256']
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for name,ref in cfg['code'].items():
        assert digest(HERE/(name+'.py'))==ref
    old,ids,counts,_ = prior.inputs(f381,f257,f348,f357)
    old_result = load(f381/'verified.json')
    assert old_result==load(f381/'scores.json') and old_result['decision']=='success'
    assert digest(f381/'verified.json')==cfg['f381']
    assert digest(f381/'setup.json')==old_result['setup']
    for key in ('f257','f348','f357','draws','torch','device','numpy'):
        assert old[key]==cfg[key]
    assert cfg['writer_bytes']==(f357/'Three.pt').stat().st_size
    assert cfg['router_bytes']==(f381/'Three.pt').stat().st_size
    assert cfg['frozen']==old['qualification']['Three']['frozen']
    for key,ref in old_result['raw'].items():
        assert digest(f381/key)==ref
    router = old_result['training']['Three']
    assert digest(f381/'Three.pt')==router['weights']
    assert digest(f381/'Three-steps.npz')==router['log']
    with np.load(f381/'Three-steps.npz') as z:
        assert prior.sha(z['16384'])==cfg['pilot']['loc']
    with np.load(f348/'panel.npz') as z:
        pilot = z['windows'][z['arrival'].ravel()[:512],:128].reshape(-1,8,16)[:,:,8:]
    order,lr = schedules()
    assert cfg['order']==order and cfg['rates']==prior.sha(lr)
    with np.load(f348/'panel.npz') as z:
        quotes = z['windows'][z['arrival'].ravel()[:512],:128].reshape(-1,8,16)[:,:,:8]
    assert cfg['pilot']['duplicate_donors']==(quotes==np.roll(quotes,256,axis=0)).all(-1).sum()
    return cfg,ids,counts,old_result,pilot,lr


def training(out,meta,summary,pilot,lr):
    both = []
    for k in ('Side','Self'):
        result = summary['training'][k]
        assert digest(out/(k+'.pt'))==result['weights']
        assert (out/(k+'.pt')).stat().st_size==result['bytes']
        assert result['initial']==meta['checks'][k]['initial']==meta['checks']['Side']['initial']
        n = result['steps']
        f = out/(k+'-steps.npz')
        assert digest(f)==result['log']
        with np.load(f) as z:
            eq(z['rates'],lr[:n])
            loss = z['trace']
            assert loss.shape==(n,5) and np.isfinite(loss).all()
            np.testing.assert_allclose(loss[:,0],loss[:,2]+.5*loss[:,3],rtol=1e-6)
            assert np.all((loss[:,4]>=0)&(loss[:,4]<=1))
            stages = {str(j) for j in [0,500,2000,4000,8000,STEPS,n] if j<=n}
            assert set(z)==stages|{'rates','trace'}
            history = {}
            for j in stages:
                assert z[j].shape==pilot.shape and z[j].max()<10000
                right = z[j]==pilot
                history[j] = dict(acc=float(right.mean()),exact=np.count_nonzero(right.all(2)))
            both.append(z['0'])
        assert history==result['history'] and history['0']==meta['pilot']['direct']
        assert history['0']['exact']==511
        poor = n>=4000 and all(history[j]['acc']<history['0']['acc']-.05 for j in ('2000','4000'))
        if poor:
            assert n==4000 and result['reason']=='pilot dropped over five points'
        else:
            assert result['reason']==('complete' if n==STEPS else 'timeout')
    eq(*both)


def intervention(where,z):
    """Verify each of four input fingerprints, including the two independent donor swaps."""
    direct,live = z['direct'],z['routed']
    assert direct.shape==(len(where),8,4,32) and live.shape==direct.shape
    eq(live[:,:,:3],direct[np.arange(len(where))[:,None],where,:3])
    eq(live[:,:,3],direct[:,:,3])
    for mode,ref in [('Direct',direct),('Routed',live)]:
        eq(z['Side'+mode],ref)
        eq(z['Self'+mode],ref[:,:,[0,1,2,1]])
    root,quote = z['DonorRoot'],z['DonorCue']
    rolled = np.roll(direct,len(where)//2,0)
    eq(root[:,:,:3],rolled[:,:,:3])
    eq(root[:,:,3],direct[:,:,3])
    eq(quote[:,:,:3],direct[:,:,:3])
    eq(quote[:,:,3],rolled[:,:,3])


def record(where,pred,truth,original):
    right = where==np.arange(8)
    ids = np.count_nonzero(pred==truth,axis=2)
    valid = ids==8
    joint = valid&right
    old = np.all(original==truth,axis=2)
    row = dict(found=right.sum(),joint=joint.sum(),ids=ids.sum(),exact=valid.sum(),
               gained=(valid&~old).sum(),lost=(old&~valid).sum(),
               joint_gain=(valid&~old&right).sum(),joint_loss=(old&~valid&right).sum())
    return row,dict(joint=joint.sum(1),ids=ids.sum(1),exact=valid.sum(1))


def gates(result,measures):
    a = measures['Side']
    d = measures['SideDirect']
    deltas = dict(joint_self=a['joint']-measures['Self']['joint'],
                  joint_original=a['joint']-measures['Unchanged']['joint'],
                  ids_self=a['ids']-measures['Self']['ids'],
                  exact_wrong_cue=d['exact']-measures['DonorCue']['exact'],
                  exact_wrong_root=d['exact']-measures['DonorRoot']['exact'])
    assert deltas.keys()==result['paired'].keys()
    scores = np.stack(list(deltas.values()))
    sample = np.random.default_rng(3871)
    size = scores.shape[1]
    boot = np.stack([scores[:,sample.choice(size,size=size,replace=True)].sum(1) for _ in range(5000)])
    limits = np.percentile(boot,[2.5,97.5],axis=0)
    checks = {}
    for i,(key,delta) in enumerate(deltas.items()):
        count = 64 if key=='ids_self' else 8
        bounds = np.array([delta.sum(),*limits[:,i]])/(count*size)
        eq(bounds,result['paired'][key])
        checks[key] = bool(bounds[1]>=.01 if key in ('joint_self','joint_original') else bounds[1]>0)
    assert checks==result['checks']
    outcome = 'success' if all(checks.values()) else 'negative'
    if any(result['training'][mode]['steps']<STEPS for mode in ('Side','Self')):
        outcome = 'inconclusive'
    assert outcome==result['decision']


def audit(out,f257,f348,f357,f381):
    meta,ids,freq,history,pilot,lr = inputs(out,f257,f348,f357,f381)
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    training(out,meta,result,pilot,lr)
    eq(history['bytes'],result['cost'])
    for k,total in history['bytes'].items():
        assert (f381/(k+'.bin')).stat().st_size==total
    cue,answers = np.split(ids.reshape(N,8,16),2,axis=2)
    direct = np.tile(np.arange(8),(N,1))
    keys,decoded = prior.literals(f381,ids,freq)
    eligible = np.stack([(cue==cue[:,j,None]).all(-1).sum(1)==1 for j in range(8)],axis=1)
    for k,loc in [('LiteralDirect',direct),('LiteralPrefix',prior.lookup(cue,keys)),('ExactPrefix',prior.lookup(cue,cue))]:
        returned = decoded[np.arange(N)[:,None],loc]
        assert prior.counts(loc,returned,answers,eligible)==result['literal'][k]
    assert digest(out/'inputs.npz')==result['proof'] and digest(out/'results.npz')==result['readout']
    with np.load(out/'results.npz') as z:
        where = z['address']
        assert where.shape==(N,8) and where.max()<8
        with np.load(out/'inputs.npz') as signatures:
            intervention(where,signatures)
            ties = np.all(cue==np.roll(cue,N//2,axis=0),axis=-1)
            eq(ties,np.all(signatures['SideDirect']==signatures['DonorCue'],axis=(2,3)))
            assert result['duplicate_donors']==int(ties.sum())
            eq(z['DonorCue'][ties],z['SideDirect'][ties])
        with np.load(f381/'Three.npz') as old:
            eq(where,old['address1'])
            eq(z['Unchanged'],old['answer1'])
        with np.load(f381/'Three-audit.npz') as old:
            eq(z['UnchangedDirect'],old['pred'].reshape(N,8,16)[:,:,8:])
        eq(z['Self'],z['SelfDirect'][np.arange(N)[:,None],where])
        right = where==direct
        eq(z['Side'][right],z['SideDirect'][right])
        rows,measures = {},{}
        for k in ('Unchanged','Self','Side','UnchangedDirect','SelfDirect','SideDirect','DonorCue','DonorRoot'):
            uses_address = k not in ('Unchanged','Self','Side')
            actual = direct if uses_address else where
            baseline = z['UnchangedDirect' if uses_address else 'Unchanged']
            pred = z[k]
            assert pred.shape==answers.shape and pred.dtype==np.uint16 and pred.max()<10000
            rows[k],measures[k] = record(actual,pred,answers,baseline)
        assert rows==result['rows']
    gates(result,measures)
    print('F387 CPU audit passed',len(rows),'conditions',N*8,'queries',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==6
    audit(*map(Path,sys.argv[1:]))
