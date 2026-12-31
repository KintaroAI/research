"""F584. Recover frozen alarm scores, transpositions and causal guarded prices independently."""
import numpy as np

from audit257 import digest,load
from audit564 import price
from audit569 import independent,eq,near
from audit574 import joint,posterior
from audit575 import calls,NAMES as OLD
from audit582_model import signals,NAMES as NEW

PRIOR = 'fefc5ae64e049acb4e3448b008706d9f056802dda506269d86338bb87d2803e9'
FIT = '20bd67c6d94e2240cbaa9f365dc3c5ea3d6294cfb641b05ac92500ad91233302'


def frozen(root):
    p = root/'exp_00582/001_changeprice'
    prior = load(p/'verified.json')
    assert digest(p/'verified.json')==PRIOR and prior==load(p/'scores.json')
    assert digest(p/'setup.json')==prior['setup']
    assert digest(p/'fit.npz')==FIT==prior['files']['fit']
    with np.load(p/'fit.npz') as f:
        fitted = dict(f)
    eq(fitted['cuts'],[prior['budget']['threshold'][k] for k in NEW])
    assert fitted['b'].shape==(103,)
    return fitted


def material(text,tag,phase):
    # Construct each transposition directly from the preceding original text.
    rows = []
    for i,offset in enumerate(phase):
        start = 65536+512*i
        stop = start+512
        begin = start-15873
        cut = start+offset
        a,b = cut-128,cut-4224
        if tag=='Intact':
            row = text[begin:stop]
        else:
            earlier = text[a:cut] if tag=='Interrupted' else text[begin-128:begin]
            row = np.concatenate((text[begin:b],earlier,text[b:a],text[cut:stop]))
            eq(row[11649+offset:11777+offset],earlier)
        eq(row[15873+offset:16001+offset],text[cut:cut+128])
        rows.append(row)
    a = np.stack(rows)
    assert a.shape==(len(phase),16385)
    return a


def ticks(f,detector):
    controls = dict(zip(OLD,calls(f),strict=True))
    allow,always = controls['Original'],controls['Four']
    prices = signals(f,detector)
    for i,k in enumerate(NEW):
        if k+'Score' in f:
            near(f[k+'Score'],prices[k],1.e-10)
        controls[k] = always | (allow & (prices[k]>detector['cuts'][i]))
    return controls


def reconstruct(f,text,tag,phase,detector):
    eq(f['phase'],phase)
    eq(f['end'],512)
    x = material(text,tag,phase)
    # F564 reconstructs all model prices, visible histories and sampled tree locations.
    price(f,x,f['end'])
    for i,row in enumerate(x):
        padded = np.r_[np.full(530,65535,dtype='u2'),row]
        for key,hist in [('NearVotes',512),('FullVotes',16384)]:
            eq(f[key][i],independent(padded,16403,512,hist))
    anchor = posterior(f['Local512'].reshape(-1,512),f['NearVotes'])
    near(anchor,f['Anchor'])
    local = f['Local']
    proposed = joint(f['Local96'],f['Tree'],.5,32)[0]
    decisions = ticks(f,detector)
    for k,use in decisions.items():
        eq(use,f[k+'Calls'])
        active = np.where(use.reshape(-1,4).repeat(32,1),proposed,local)
        alt = joint(local,active,.125,128)[0].reshape(-1,512)
        cost = joint(anchor,posterior(alt,f['FullVotes']),.05,512)[0]
        near(cost,f[k],1.e-9)
    return decisions
