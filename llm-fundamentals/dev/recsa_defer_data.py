"""F575. Compute release decisions from earlier local forecasts only."""
import numpy as np
from recsa_warrant_data import bind,streams,TRIPLE
from recsa_echo_index import estimate
from recsa_nested_mix import mix
from recsa_lookback_policy import issue
from subword_common import digest,load

NAMES=('Original','Four','Two','Positive','Tail','Pace','Never')


def release(local,long,calls):
    original=calls.reshape(-1,16)
    past=(long-local).reshape(-1,16,32).sum(2)
    totals=np.c_[np.zeros(len(past)),past[:,:-1]].cumsum(1)
    tail=totals.copy()
    tail[:,2:]-=totals[:,:-2]
    return dict(Original=original,Four=original&(totals>=4),Two=original&(totals>=2),
                Positive=original&(totals>0),Tail=original&(tail>=4),
                Pace=original&(np.arange(16)%4==0),Never=original&False)


def bindings(root):
    w=root/'exp_00574/001_warrant'
    cfg=bind(root)
    setup=load(w/'setup.json')
    assert all(setup[k]==v for k,v in cfg.items())
    prior=load(w/'verified.json')
    assert prior==load(w/'scores.json') and prior['setup']==digest(w/'setup.json')
    for tag,h in prior['files'].items():
        assert digest(w/(tag+'.npz'))==h
    cfg['f574']=digest(w/'verified.json')
    return cfg


def source(root):
    for name,data,small,full,end,refs in streams(root):
        price='exp_00564/001_phase' if name in TRIPLE else 'exp_00567/001_tape'
        with np.load(root/price/(name+'.npz')) as m:
            for k in ('Local96','Tree','History_calls'):
                data[k]=m[k]
        with np.load(root/'exp_00574/001_warrant'/(name+'.npz')) as f:
            refs={k:f[k] for k in ('Anchor','Guard','GuardCopy')}
        yield name,data,small,full,end,refs


def predict(lib,data,small,full,refs,check=False):
    local=data['Local']
    original=data['History_calls']
    allow=release(local,data['Local512'],original)
    def add(y,e):
        return np.stack([estimate(lib,a,b)[0] for a,b in zip(y,e)])
    a=add(data['Local512'],small)
    np.testing.assert_array_equal(a,refs['Anchor'])
    result=dict(Anchor=a)
    for k in (('Original','Never') if check else NAMES):
        yes=allow[k]
        forecast=issue(local.reshape(-1,128),data['Local96'],data['Tree'],
                       yes.reshape(-1,4)).reshape(local.shape)
        if k=='Original':
            np.testing.assert_array_equal(forecast,data['History'])
        if k=='Never':
            # F563's no-call operation mixes two identical local estimates.
            np.testing.assert_allclose(forecast,local,atol=1.e-12,rtol=0)
            forecast=local
        result[k]=mix(a,add(forecast,full),.05,512)[0]
        result[k+'Calls']=yes
    np.testing.assert_array_equal(result['Original'],refs['Guard'])
    np.testing.assert_array_equal(result['Never'],refs['GuardCopy'])
    return result
