"""Independent CPU checks for the per-head gate and the measured quality tradeoff."""
import numpy as np

import audit239


def features(dots, levels, logits):
    v = logits.astype(float)
    prob = np.exp(v-np.logaddexp.reduce(v, axis=1)[:, None])
    entropy = -np.sum(prob*np.log(np.maximum(prob, 1e-300)), axis=1)
    peak, mass = [], []
    for z, l in zip(dots.astype(float), levels, strict=True):
        zmax = z[l >= 0].max()
        weight = np.exp(z-zmax)*np.exp2(l.astype(float))
        total = weight[l >= 0].sum()
        peak.append(z[l > 0].max()-zmax-np.log(total))
        mass.append(weight[l > 0].sum()/total)
    return np.array([peak, mass, np.repeat(entropy, 4)]).reshape(3, -1, 4)


def threshold_errors(values, p, cuts):
    vals = np.sort(values, axis=0)
    k = (len(vals)-1)*p
    i = int(k)
    expected = vals[i]+(k-i)*(vals[min(i+1, len(vals)-1)]-vals[i])
    return (abs(expected-cuts)>1e-10).tolist()


def measures(z, ref, label):
    logp = z[np.arange(len(label)), label].astype(float)-np.logaddexp.reduce(z.astype(float), axis=1)
    return np.stack([-logp/np.log(2.), audit239.js(z, ref), z.argmax(1)==ref.argmax(1)], axis=1)


def wins(scores):
    s = np.asarray(scores)
    return ((s[:, 0, 0]>s[:, 0, 1]) & (s[:, 1, 1]>s[:, 1, 0])).astype(int)


def check(docs, cases, summary, passed):
    base = wins(cases['Base']['scores'])
    ref = wins(cases['Key4']['scores'])
    assert len(docs)==32 and len(base)==128
    for sample in [cases, *docs]:
        assert sample['Peak']['opens']==sample['Rotate']['opens']
        assert sample['Key4']['opens']==sample['Key4']['eligible']
        assert sample['Base']['opens']==0
    for a, c in cases.items():
        s = summary[a]
        h = wins(c['scores'])
        assert s['both']==int(h.sum())
        assert s['vs']['won']==int((h>base).sum()) and s['vs']['lost']==int((h<base).sum())
        if a!='Full':
            active = sum(r[a]['opens'] for r in docs)
            total = sum(r[a]['eligible'] for r in docs)
            assert abs(s['ordinary_share']-active/total)<1e-12
        for k in ('bpb', 'agree', 'js'):
            assert abs(s[k]-sum(r[a][k] for r in docs)/len(docs))<1e-9
    p, b, k = (summary[a] for a in ('Peak','Base','Key4'))
    keep = wins(cases['Peak']['scores']).sum()-base.sum()
    ok = (p['ordinary_share']<=.125 and ref.sum()>base.sum() and 10*keep>=7*(ref-base).sum()
          and p['vs']['ci'][0]>0 and b['js']>k['js'] and 2*p['js']<=b['js']+k['js']
          and p['rotate_ci'][0]>0 and p['bpb']<=b['bpb']+.005)
    assert bool(ok)==passed
