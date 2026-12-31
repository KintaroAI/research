"""F546. Check shared reads, priors, issued forecasts and paired savings on CPU."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

from audit257 import digest,load
from audit524 import archive,close,feature_rows,predict,replay
import recsa_sharedprice_data as data

eq = np.testing.assert_array_equal
NAMES = ['Recent','Three','Two','Quick','Shared','Tail','Cosine','Pointer']


def charge():
    # Every number below is the sequence length actually input to the reader.
    common = [127,255,255]
    prices = [63,95]+[159,127]*2
    seq = dict(Recent=[127],Pointer=[127],Three=prices+common,Two=prices+common[:2],
               Quick=[95,159,159]+common,Shared=common,Tail=[127,191,191],Cosine=common[:2])
    work = {}
    for k,segments in seq.items():
        old = {'Recent':0,'Pointer':0,'Cosine':1,'Two':1}.get(k,2)
        checked = 2 if k == 'Two' else old
        projected = 32*(1+old+2*int(checked>0)+3*checked)
        work[k] = [sum(segments),projected]
    return work


def prior(z,a,name,params):
    cos = a['cosine']
    if name == 'Cosine':
        cos = np.repeat(cos.max(1,keepdims=True),2,axis=1)
    net,mu,sd = params
    features = np.clip((feature_rows(dict(z,cosine=cos))-mu)/sd,-8.,8.)
    w = predict(net,features)
    if name in ('Cosine','Two'):
        chosen = a['cosine'].argmax(1) if name=='Cosine' else w[:,1:].argmax(1)
        if name == 'Cosine':
            # Recover the one-record logit ratio then normalize on two columns.
            odds = w[:,1]/(w[:,0]-.25)
            mass = .75*odds/(1+odds)
        else:
            mass = 1-w[:,0]
        w.fill(0)
        w[:,0] = 1-mass
        w[np.arange(len(w)),1+chosen] = mass
    close(w,z['w'])
    close(w.sum(1),1.)
    assert w[:,0].min()>=.25 and (w>=0).all()
    return w


def predictions(a,params,raw,report):
    q = a['query']
    assert q.shape == (6144,96) and a['target'].shape == (6144,32)
    eq(raw['Recent']['cost'],a['suffix'])
    z = raw['Pointer']
    close(z['cost'],a['pointer'])
    close(z['gate'],a['gate'])
    eq(z['copy']>0,a['copy'])
    close(z['cost'],-np.log2(np.exp2(-a['suffix'])*(1-z['gate'])+z['gate']*z['copy']))
    ref = raw['Three']
    weights = {}
    for k in NAMES[1:-1]:
        z = raw[k]
        eq(z['read'][:,0],a['suffix'])
        if k in ('Three','Shared','Quick'):
            eq(z['read'],a['views'])
        elif k in ('Cosine','Two'):
            chosen = a['cosine'].argmax(1) if k=='Cosine' else a['w'][:,1:].argmax(1)
            eq(z['read'][:,1],a['views'][np.arange(len(q)),1+chosen])
            eq(z['read'][:,1],z['read'][:,2])
        if k in ('Three','Two'):
            eq(z['observed'],a['observed'])
            eq(z['reference'],a['reference'])
            close(z['w'],a['w' if k=='Three' else 'collapsed'])
            close(z['cost'],a['three' if k=='Three' else 'two'])
        elif k == 'Quick':
            eq(z['observed'],a['single'])
            eq(z['reference'],a['quick'])
        else:
            eq(z['reference'],raw['Shared']['reference'])
            if k == 'Cosine':
                eq(z['observed'][:,0],raw['Shared']['observed'][np.arange(len(q)),chosen])
                eq(z['observed'][:,0],z['observed'][:,1])
        w = weights[k] = prior(z,a,k,params)
        close(replay(w,z['read']),z['cost'])
        if k in report['drift']:
            d = report['drift'][k]
            change = abs(z['observed']-a['observed'])
            delta = abs(w[:,0]-a['w'][:,0])
            close([d[key] for key in ('price','largest','weight','max_weight')],
                  [change.mean(),change.max(),delta.mean(),delta.max()])
            assert d['changed'] == np.sum(w[:,1:].argmax(1) != a['w'][:,1:].argmax(1))
    close(raw['controls']['Exchange'],replay(weights['Shared'][:,[0,2,1]],ref['read']))
    close(raw['controls']['TailPrior'],replay(weights['Tail'],ref['read']))


def clock(log,raw,measure):
    assert len(log['rounds']) == 8 and log['uuid'].startswith('GPU-')
    rng = np.random.default_rng(5461)
    take = np.stack([rng.choice(3072,64,replace=False) for _ in range(2)])
    eq(log['sample'],take)
    for j,row in enumerate(log['rounds']):
        assert row['order'] == NAMES[j:]+NAMES[:j]
        for k in NAMES:
            for i,t in enumerate(row['data'][k]):
                assert t['reader'] > 0 and t['search'] >= 0
                assert (k == 'Recent') == (t['search']==0)
                close(t['total'],t['reader']+t['search'])
                a = np.ascontiguousarray(raw[k]['cost'][take[i]+3072*i])
                assert sha256(a).hexdigest() == t['reference']
    for s in ('reader','search','total'):
        durations = {k:np.array([[x[s] for x in row['data'][k]]
                     for row in log['rounds']]).sum(1) for k in NAMES}
        for k,v in durations.items():
            obs = measure[k][s]
            close([obs['low'],obs['median'],obs['high']],np.percentile(v,[0,50,100]))
            if s != 'search':
                for field,base in zip(('ratio','vs_Quick','vs_Pointer'),('Three','Quick','Pointer')):
                    close(obs[field],np.percentile(v/durations[base],50))
                assert obs['faster'] == (v < durations['Three']).sum()


def scoring(a,raw,r):
    bank = [np.flatnonzero(a['present']==b) for b in (True,False)]
    indices = [ix[np.argsort(a['ask'][ix])] for ix in bank]
    eq(a['ask'][indices[0]],np.arange(3072))
    eq(a['ask'][indices[1]],np.arange(3072))
    shard = a['shard'][indices[0]]
    eq(shard,a['shard'][indices[1]])
    close(r['baseline'],a['suffix'].mean())
    all_costs = {**{k:raw[k]['cost'] for k in NAMES},**raw['controls']}
    values = {}
    for k,cost in all_costs.items():
        t = r['arms'][k]
        d = a['suffix']-cost
        close(d.mean(),t['balanced'])
        rows = []
        for label,ix in zip(('present','missing'),indices):
            gain = d[ix].sum(1)
            loss = np.maximum(-gain,0)
            assert t[label]['harmed'] == (loss>0).sum()
            close([t[label][field] for field in ('saved','first','lost','worst')],
                  [gain.mean()/32,d[ix,0].mean(),loss.sum(),loss.max()])
            rows.append(gain/32)
        values[k] = np.array(rows)
    x,base = values['Shared'],values['Three']
    checks = dict(present=x[0],missing=x[1],balanced=x.mean(0),present90=x[0]-.9*base[0],
                  balanced90=x.mean(0)-.9*base.mean(0),extra=base[1]-x[1],
                  harm=(x[1]<0)*1.-(base[1]<0))
    for k,y in values.items():
        if k not in ('Recent','Shared'):
            checks['vs_'+k] = x.mean(0)-y.mean(0)
    rng = np.random.default_rng(5462)
    table = np.column_stack(list(checks.values()))
    samples = np.zeros((5000,len(checks)))
    for group in (0,1):
        group_values = table[shard==group]
        for i in range(0,5000,100):
            idx = rng.integers(len(group_values),size=(100,len(group_values)))
            counts = np.stack([np.bincount(x,minlength=len(group_values)) for x in idx])
            samples[i:i+100] += counts @ group_values
    for i,k in enumerate(checks):
        close(r['effects'][k],[table[:,i].mean(),*np.quantile(samples[:,i]/3072,[.025,.975])])


def verdict(r):
    a,b = r['arms']['Shared'],r['arms']['Three']
    ci = r['effects']
    y = b['present']['saved']
    keep = y>0 and b['balanced']>0 and a['balanced'] >= .95*b['balanced']
    keep &= a['present']['saved'] >= .95*y and ci['vs_Exchange'][0]>0
    strong = all(ci[k][1]>0 for k in ('balanced90','present90','vs_Exchange'))
    safe = b['missing']['saved']-a['missing']['saved'] <= .001
    safe &= a['missing']['harmed']-b['missing']['harmed'] <= 3072*.02
    clear = ci['extra'][2] < .002
    time = r['timing']['Shared']
    fast = time['total']['ratio'] < 1 and time['reader']['ratio'] <= .85
    for k,ok,bounds in [('quality',keep,strong),('safety',safe,clear),('speed',fast,True),
                        ('decision',keep and safe and fast,strong and clear)]:
        assert r[k] == ('negative' if not ok else 'success' if bounds else 'inconclusive')


def main(out,root):
    spec,paths,_ = data.bind(root)
    cfg,r = load(out/'setup.json'),load(out/'verified.json')
    assert all(cfg[k] == v for k,v in spec.items()) and cfg['work'] == charge()
    assert r == load(out/'scores.json') and digest(out/'setup.json') == r['setup']
    assert digest(out/'timings.json') == r['time_sha']
    assert cfg['pilot']['supplied']>=.02 and all(z['value']==0 for z in cfg['observations'])
    raw = {k:archive(out,r,k) for k in NAMES+['controls']}
    net = {k:v.numpy() for k,v in torch.load(paths[524]/'Utility.pt',weights_only=True,
                                             map_location='cpu').items()}
    with np.load(paths[524]/'training.npz') as source:
        params = (net,source['mean'],source['scale'])
    panel = data.panel(paths)
    predictions(panel,params,raw,r)
    clock(load(out/'timings.json'),raw,r['timing'])
    scoring(panel,raw,r)
    verdict(r)
    print('Confirmed frozen forecasts, shared and separate priors, intervals, work and paired timing.')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
