"""F440. Independently count costs, correct reconstructions and paired groups on CPU."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from audit418 import arrays, costs, digest, load, same, check_intervals

eq = np.testing.assert_array_equal
ARMS = ['MeanB','MeanA','Recent','Joint','Predict']


def inputs(root,s,packet):
    p = root/'exp_00257/001_corpus'
    q = root/'exp_00418/001_bridge'
    other = root/'exp_00430/001_trust'
    with np.load(q/'inputs.npz') as raw:
        for key,label in [('base','report'),('pilot','pilot')]:
            eq(packet[key],raw[label])
    with np.load(other/'records.npz') as raw:
        eq(packet['other'],raw['text'][:,48:88])
    freq = load(p/'verified.json')['splits']['train']['frequencies']
    possible = [i for i,n in enumerate(freq) if 3000<=n<=30000]
    eq(np.random.default_rng(4401).permutation(possible)[:476],packet['held'])
    pieces = [bytes.fromhex(word) for word in load(p/'pieces.json')]
    for key,h in s['panel'].items():
        assert sha256(packet[key].tobytes()).hexdigest()==h
    statements = np.vstack([packet[k][:,:16] for k in ('base','other','pilot')])
    blocked = np.sort(np.unique(np.ascontiguousarray(statements).view('V32').ravel()))
    stream = np.memmap(p/'train.bin',mode='r',dtype='<u2')
    boundary = np.array([10 in word for word in pieces])
    for key,total in (('writer',8388608),('listener',4194304)):
        starts = packet[key]
        assert len(starts)==len(np.unique(starts))==total and (starts%8==0).all()
        if key=='writer':
            assert starts.min()>=0 and starts.max()+24<=210000000
        else:
            assert starts.min()>=212000000 and starts.max()+24<=len(stream)
            boundary[packet['held']] = True
        for block in np.split(starts,total//131072):
            r = stream[block[:,None]+np.arange(24)]
            assert not boundary[r].any()
            query = np.ascontiguousarray(r[:,:16]).view('V32').ravel()
            idx = np.minimum(np.searchsorted(blocked,query),len(blocked)-1)
            assert not (blocked[idx]==query).any()


def predictions(raw,label,rows):
    expected = np.c_[rows[:,16:24],rows[:,32:40]]
    if len(rows)==8192:
        return costs(raw,label,expected)
    scores = raw[label+'_sample'].astype('f8')
    eq(raw[label+'_pred'][:2],scores.argmax(2))
    chosen = np.take_along_axis(scores,expected[:2,:,None],axis=2)
    eq(raw[label+'_chosen'][:2],chosen.squeeze(2))
    mass = np.logaddexp.reduce(scores,axis=2)
    same(raw[label+'_total'][:2],mass)
    v = raw[label+'_total']-raw[label+'_chosen']
    assert v.shape==(4096,16) and v.min()>=0 and np.isfinite(v).all()
    return v*np.log2(np.e)


def groups(rows):
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[tuple(r[14:16])].append(i)
    clustered = [v for _,v in sorted(groups.items()) if len(v)>1]
    donor = np.arange(len(rows))
    for g in clustered:
        donor[g] = [g[-1]]+g[:-1]
    strict = np.array([not set(row[:16])&set(row[16:24]) for row in rows])
    absent = np.zeros((len(rows),8),bool)
    for i,j in enumerate(donor):
        if i==j:
            continue
        observed = set(rows[i,:16])|set(rows[j,:16])
        absent[i] = [t not in observed for t in rows[i,16:24]]
    return clustered,strict,absent


def summary(records,packet,key,out):
    rows = packet[key]
    z = records['summary'][key]
    for arm in ('Predict','Joint'):
        v = arrays(out/('A'+arm+key+'.npz'))
        meta = records['phase_one'][arm][key]
        same(predictions(v,'direct',rows)[:,:8].mean(),meta['bits'])
        if 'restore' in v:
            same((v['restore']==rows[:,:15]).mean(),meta['ordered'])
    cluster,strict,absent = groups(rows)
    held = np.isin(rows[:,:15],packet['held'])
    cases = held.any(1)
    observed = sum(map(len,cluster)),strict.sum(),absent.sum(),cases.sum()
    assert observed==((4441,1053,24799,1596) if key=='base' else (1937,496,10772,754))
    n = len(rows)
    den = np.ones(n)
    direct,correct = {},{}
    effects = {k:v['effects'] for k,v in z.items()}
    story,pair = {},{}
    for k in ARMS:
        item = z[k]
        v = arrays(out/('B'+k+key+'.npz'))
        truth = predictions(v,'direct',rows)
        now = truth[:,:8].mean(1)
        direct[k] = now
        same(item['first'],truth[:,0].mean())
        same(item['bits'],now.mean())
        same(item['strict'],now[strict].mean())
        same(item['held'],now[cases].mean())
        same(item['delayed'],truth[:,8:].mean())
        eq(v['example'].argmax(2),v['restore'][:2])
        hits = v['restore']==rows[:,:15]
        same(item['positions'],hits.mean(0))
        same(item['ordered'],hits.mean())
        assert item['all']==hits.all(1).sum()
        same(item['held_accuracy'],hits[held].mean())
        correct[k] = hits.mean(1)
        story[k,'reverse'] = predictions(v,'reverse',rows)[:,:8].mean(1)-now,den
        delta = (predictions(v,'ending',rows)-truth)[:,:8]
        pair[k,'exchange'] = [delta[g].sum() for g in cluster],[8*len(g) for g in cluster]
        pair[k,'neither'] = ([delta[g][absent[g]].sum() for g in cluster],
                             [absent[g].sum() for g in cluster])
    for k in ('Joint','Predict'):
        for other in ('MeanA','MeanB','Recent'):
            story[k,other] = direct[other]-direct[k],den
        for k2,idx in (('strict',strict),('held',cases)):
            story[k,k2] = np.where(idx,direct['MeanB']-direct[k],0),idx*1.
        for m in 'AB':
            story[k,'read'+m] = correct[k]-correct['Mean'+m],den
    story['Joint','Predict'] = direct['Predict']-direct['Joint'],den
    story['Joint','readPredict'] = correct['Joint']-correct['Predict'],den
    check_intervals(effects,story,n,4411)
    check_intervals(effects,pair,len(cluster),4412)
    states = {}
    for k in ('Joint','Predict'):
        tests = ['MeanA','MeanB','Recent','exchange','readA','readB']
        e = effects[k]
        passed = min(e[label]['mean'] for label in tests)>=.02
        passed &= min(e['strict']['mean'],e['neither']['mean'])>0
        certain = min(e[label]['ci95'][0] for label in tests+['strict','neither'])>0
        states[k] = 'negative' if not passed else 'success' if certain else 'inconclusive'
        assert states[k]==z[k]['decision']
    return states


def inspect_training(out,s):
    assert len(s['training'])==7
    for key,rec in s['training'].items():
        assert digest(out/(key+'.pt'))==rec['weights']
        assert digest(out/(key+'.npz'))==rec['log']
        assert load(out/(key+'.json'))==rec and rec['setup']==s['setup']
        assert rec['final']!=rec['initial']
        total = 32768 if key.startswith('A') else 16384
        assert rec['steps']==total and set(rec['pilots'])=={'4096',str(total)}
        for m in rec['pilots'].values():
            assert m['saving']>=.02
            if key!='APredict':
                assert m['gain']>=.02
        logs = arrays(out/(key+'.npz'))
        assert logs['trace'].shape==(total,4) and np.isfinite(logs['trace']).all()
        assert (logs['trace'][:,1]>0).all()
        if key.startswith('B'):
            assert (logs['trace'][:,3]>0).all()
        step = np.arange(1,total+1,dtype=float)
        schedule = np.where(step<=512,step/512,.55+.45*np.cos((step-512)*np.pi/(total-512)))
        same(logs['rates'],schedule*.0005)


def main(out,root):
    cfg,s = load(out/'setup.json'),load(out/'verified.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    assert digest(out/'inputs.npz')==cfg['packet']
    packet = arrays(out/'inputs.npz')
    inputs(root,cfg,packet)
    inspect_training(out,s)
    for k,h in s['raw'].items():
        assert digest(out/(k+'.npz'))==h
    assert all(v['saving']>=.02 for v in cfg['baseline']['history'].values())
    states = [summary(s,packet,key,out) for key in ('base','other')]
    for k,verdict in s['decisions'].items():
        order = ['negative','inconclusive','success']
        assert verdict==order[min(order.index(v[k]) for v in states)]
    assert s['decision']==s['decisions']['Joint']
    print('CPU verified source windows, exclusions, costs, reconstruction, intervals and outcomes',
          s['decisions'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
