"""F265. CPU-only reconstruction of the two channels, chosen addresses and paired decision."""
from itertools import product
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load
import audit259
import audit260
import audit261
import subword_events as events
import subword_return as world
from subword_return import ARMS,HERE,SPEC


def inputs(out,f257,f259,f260):
    setup = load(out/'setup.json')
    assert '3090' in setup['device']
    assert setup['spec_sha256'] == digest(SPEC)
    task = load(SPEC)
    assert task['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    gates = task['input']+task['control']+task['measurement']
    for gate,fact in zip(gates,setup['observations'],strict=True):
        assert (gate['group'],gate['metric']) == (fact['group'],fact['metric'])
        assert gate['op'] == '==' and gate['limit'] == fact['value'] == 0
        assert fact['count'] >= gate['min_count']
    assert {'subword_return','subword_consequence','audit265','audit259','audit260','audit261'} <= set(setup['code'])
    for obj in (setup,load(f259/'setup.json'),load(f260/'setup.json')):
        for name,value in obj['code'].items():
            assert value == digest(HERE/(name+'.py'))
    for name,src in (('f257',f257),('f259',f259),('f260',f260)):
        rec = load(src/'verified.json')
        assert setup[name] == digest(src/'verified.json')
        assert rec == load(src/'scores.json') and rec['setup'] == digest(src/'setup.json')
        if name != 'f257':
            assert load(src/'setup.json')['f257'] == setup['f257']
    assert load(f260/'setup.json')['f259'] == setup['f259']
    prior = load(f257/'verified.json')
    assert prior['decision'] == 'success'
    for part,item in prior['splits'].items():
        assert item['sha'] == digest(f257/(part+'.bin'))
    assert setup['weights'] == digest(f259/'Vector.pt') == load(f259/'verified.json')['updates']['Vector']['weights']
    assert load(f260/'setup.json')['weights']['Vector'] == setup['weights']
    assert load(f260/'verified.json')['raw']['Vector'] == digest(f260/'Vector.npz')
    assert setup['frozen'] == digest(out/'frozen.npz')
    for name in ARMS:
        c = setup['controls_validation'][name]
        assert c['queries'] == 6144 and c['addresses_changed'] == c['strict'] > 0
        assert c['output_changed_on_detail_swap'] > 0
    return setup


def fields(keys,text):
    """Recover coordinates directly from bytes, with no access to a future."""
    assert keys.dtype == text.dtype == np.uint8 and keys.shape[1] == 1024
    assert text.shape == (2048,1024)
    x = keys.view('<f2').astype('f4').reshape(-1,4,2,2,256)
    c = text.view('<f2').astype('f8').reshape(-1,2,256).mean(0)
    audit259._serialization(keys,x.reshape(-1,2,256),None)
    assert np.isfinite(c).all() and np.max(abs(np.linalg.norm(x,axis=-1)-1)) < .001
    return x,c


def frozen_records(setup,bank,panel,splits,f260):
    # Independently follow the ownership change using the literal 'to' / 'from' marker.
    names = set()
    for part,rows in splits.items():
        x = rows['Source']
        first,last = x[...,1],x[...,6]
        first_gives = x[...,5] == panel.words['to']
        expected = np.where(first_gives[...,None],x[..., [6,4,1]],x[..., [1,4,6]])
        np.testing.assert_array_equal(expected,rows['Consequence'][..., [1,4,6]])
        np.testing.assert_array_equal(rows['Order'][..., [1,4,6]],x[..., [1,4,6]])
        pairs = {tuple(sorted((int(a),int(b)))) for a,b in zip(first.flat,last.flat,strict=True)}
        assert not names & pairs
        names.update(pairs)
        for label in ('Source',*ARMS):
            key = part+'_'+label
            wire = bank[key]
            assert wire.shape == (x.size//8,1024)
            read = bank[key+'_read'].reshape(-1,8)
            assert 0 <= read.min() and read.max() < 10000
            same = {}
            for packet,answer in zip(wire,read,strict=True):
                assert same.setdefault(packet.tobytes(),answer.tobytes()) == answer.tobytes()
    assert setup['controls'] == world.known(bank,splits)
    for label in ARMS:
        x,c = fields(bank['report_'+label],bank['text'])
        score = audit261.balances(x,c)
        assert np.all(score[:,1] == 1) and np.all(score[:,2] == int(label=='Consequence'))
    with np.load(f260/'Vector.npz') as prior:
        assert np.array_equal(bank['report_Source'],prior['wire'])
        assert np.array_equal(bank['report_Source_read'],prior['decoded'])
        x,c = fields(prior['wire'],bank['text'])
        assert np.array_equal(c,prior['center']) and np.array_equal(x,prior['vectors'])
    audit260._arm(panel,f260/'Vector.npz','Vector',load(f260/'verified.json')['arms']['Vector'])


def training(out,setup,record,bank):
    assert record['raw'] == digest(out/'updates.npz') and 0 < record['seconds'] < 1500
    assert record['parameters'] == 2*513*512
    assert set(record['weights']) == set(record['history']) == set(ARMS)
    rng = np.random.default_rng(2651)
    epochs = []
    for _ in range(56):
        ids = np.arange(9216)
        rng.shuffle(ids)
        epochs.extend(ids.reshape(36,256))
    starts = np.stack(epochs[:2000])
    assert setup['starts'] == world.sha(starts)
    steps = record['steps']
    assert steps in (500,2000)
    with np.load(out/'updates.npz') as saved:
        np.testing.assert_array_equal(starts[:steps],saved['order'])
        log = saved['log']
        assert log.shape == (steps,2,2) and np.isfinite(log).all() and log.min() >= 0
        assert (log[0,:,1] > 0).all()
        for k in ARMS:
            assert record['weights'][k] == digest(out/(k+'.pt'))
            history = record['history'][k]
            assert set(history) == {'0','100','500',str(steps)}
            for i,entry in history.items():
                wire = saved[f'{k}_keys_{i}']
                text = saved[f'{k}_text_{i}']
                assert entry == world.calibration(wire,text,bank['validation_'+k])
                x,c = fields(wire,text)
                half = audit261.balances(x,c).mean(0)
                assert half[1] == entry['same_order'] and half[2] == entry['opposite_order']
            assert history['0']['keys'] == record['history']['Order']['0']['keys']
            assert history['0']['calibration'] == record['history']['Order']['0']['calibration']
    assert (record['history']['Order']['500']['same_order'] < .80) == (steps==500)


def normalized(x,c):
    y = (x.astype('f8')-c).reshape(len(x),4,2,-1)
    lengths = np.linalg.norm(y,axis=-1,keepdims=True)
    return np.divide(y,lengths,out=np.full_like(y,np.nan),where=lengths>0)


def alternatives(panel,x,c,scores):
    """Independently enumerate one-field edits from decoded role labels, including omissions."""
    y = panel.truth[:,0].reshape(-1,3)
    changed = y[:,None,:] != y[None,:,:]
    valid = changed.sum(-1) == 1
    pools = [valid & changed[...,j] for j in range(3)]
    complete = np.logical_and.reduce([mask.sum(1)==n for mask,n in zip(pools,(10,7,10),strict=True)])
    assert complete.sum() == 1000
    by_frame = normalized(x,c).transpose(1,0,2,3).reshape(4,len(y),-1)
    counts = np.zeros((3,3),dtype=np.int64)
    for q,r in product(range(4),repeat=2):
        if q//2 == r//2:
            continue
        # Dense evaluation is independent of the driver's sparse alternative lookup.
        sim = by_frame[q,complete] @ by_frame[r].T
        margin = sim[:,complete].diagonal()[:,None]-sim
        for j,mask in enumerate(pools):
            choices = margin[mask[complete]]
            won = np.count_nonzero(choices>1e-9)
            lost = np.count_nonzero(choices < -1e-9)
            counts[j] += (won,choices.size-won-lost,choices.size)
    for name,(won,tied,total) in zip(('donor','object','recipient'),counts,strict=True):
        s = scores[name]
        assert s['queries'] == 8000 and s['dropped'] == 432
        assert total == s['queries']*s['alternatives']
        assert s['strict'] == won/total and s['tied'] == tied/total
        assert abs(s['half_credit']-(won+.5*tied)/total)<1e-12


def routing(x,c,items,archive,checks):
    """Recompute physical addresses and all three greedy readouts in query order."""
    z = normalized(x,c)
    picks,changes = [],[]
    for q,r,d in product(range(4),range(4),range(2)):
        if q//2 == r//2:
            continue
        advantage = np.einsum('ij,ij->i',z[:,q,d],z[:,r,1]-z[:,r,0])
        left = np.arange(len(x))*8+2*r
        picks.append(left+(advantage>1e-9))
        changes.append(left+(advantage < -1e-9))
    a,b = [np.stack(batch,axis=1) for batch in (picks,changes)]
    assert world.sha(a) == checks['address_sha'] and world.sha(b) == checks['key_swap_address_sha']
    flat = archive.reshape(-1,8)
    for key,indices in (('opened',a),('keys_opened',b),('detail_opened',a^1)):
        assert np.array_equal(flat[indices],items[key])
    assert checks['queries'] == checks['output_changed_on_detail_swap'] == a.size
    assert np.count_nonzero(a!=b) == checks['output_changed_on_key_swap'] == checks['addresses_changed']


def arm(out,name,data,panel,bank,targets):
    path = out/(name+'.npz')
    assert data['raw'][name] == digest(path)
    with np.load(path) as packet:
        keys, text, pred = packet['keys'],packet['text'],packet['forecast']
        x,c = fields(keys,text)
        assert world.sha(text) == data['training']['history'][name]['2000']['calibration']
        assert pred.shape == panel.ids.shape and 0 <= pred.min() and pred.max() < 10000
        keyed = {}
        for k,y in zip(keys,pred.reshape(-1,8),strict=True):
            assert keyed.setdefault(k.tobytes(),y.tobytes()) == y.tobytes()
        for label in ARMS:
            want = targets[label]
            rec = data['forecast'][name][label]
            assert rec == world.recovery(pred,want)
            assert rec['both_actors'] == np.mean(np.all(pred[..., [1,6]] == want[..., [1,6]],axis=-1))
        detail = bank['report_Source_read']
        assert np.array_equal(detail,panel.ids)
        checks = data['interventions'][name]
        routing(x,c,packet,detail,checks)
        raw = dict(vectors=x,center=c)
        assert checks == world.intervention(raw,detail,packet['opened'],packet['keys_opened'],packet['detail_opened'])
    result = data['arms'][name]
    assert result == events.score(panel,x,detail,center=c)
    audit260.independent(panel,x,detail,c,result)
    diagnostics = data['diagnostics'][name]
    z = world.directions(raw)
    _,votes = world.addresses(z,z)
    assert diagnostics['directional'] == world.grouped_hits(votes)
    assert diagnostics['unique'] == len(keyed) == result['usage']['unique']
    assert diagnostics['duplicates'] == len(keys)-len(keyed)
    assert diagnostics['rank'] == audit259._rank(x.reshape(-1,512))
    assert diagnostics['slots'] == [audit259._rank(x.reshape(-1,2,256)[:,j]) for j in range(2)]
    alternatives(panel,x,c,data['shortcuts'][name])
    return audit261.balances(x,c)


def audit(out,f257,f259,f260,cache):
    setup = inputs(out,f257,f259,f260)
    data = load(out/'verified.json')
    assert data == load(out/'scores.json') and data['setup'] == digest(out/'setup.json')
    report = events.build(f257,cache)['report']
    assert report.audit == setup['panel']
    splits,meta = world.build(f257,cache,report)
    assert setup['data'] == meta
    with np.load(out/'frozen.npz') as packed:
        bank = dict(packed)
    frozen_records(setup,bank,report,splits,f260)
    training(out,setup,data['training'],bank)
    assert set(data['validation_decodes']) == set(ARMS)
    assert all(len(sig)==64 for sig in data['validation_decodes'].values())
    stopped = data['training']['steps'] == 500
    assert load(out/'agreement.json') == dict(frozen=len(bank),validation=2,report=0 if stopped else 2,errors=0)
    if stopped:
        assert data['decision'] == 'inconclusive'
        assert set(data) == {'training','decision','setup','validation_decodes'}
        assert all(not (out/(name+'.npz')).exists() for name in ARMS)
    else:
        scores = {k:arm(out,k,data,report,bank,splits['report']) for k in ARMS}
        assert data['storage'] == dict(key_bytes=1024,detail_bytes=1024)
        prior = audit261.balances(*fields(bank['report_Source'],bank['text']))
        for name in ARMS:
            assert data['paired_vs_frozen'][name] == audit261.effects(report.groups,scores[name]-prior)
        paired = audit261.effects(report.groups,scores['Consequence']-scores['Order'])
        assert paired == data['paired']
        op = paired['opposite_order']
        passed = bool(audit260.passes(data['arms']['Consequence']) and
                      op['estimate'] >= .10 and op['ci95'][0] > 0)
        assert data['decision'] == ('success' if passed else 'negative')
        assert data['all_roles'] == (passed and all(
            data['shortcuts']['Consequence'][name]['half_credit'] > .60
            for name in ('donor','object','recipient')))
    print('F265 independent CPU audit',data['decision'])


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
