"""F581. Detect an abrupt context change from completed forecasts."""
import numpy as np
from subword_common import load,digest
from recsa_defer_data import release,issue
from recsa_echo_index import estimate,CODE
from recsa_nested_mix import mix

RULES=('Suffix','Lower','FullBlock','Match','Either','HalfBit')
OLD=('Original','Never','Four')


def bindings(root):
    src=root/'exp_00579/001_permute'
    result=load(src/'verified.json')
    assert result==load(src/'scores.json') and result['setup']==digest(src/'setup.json')
    prior=load(src/'setup.json')
    assert prior['cpp']==digest(CODE)
    assert prior['f575']==digest(root/'exp_00575/001_defer/verified.json')
    assert prior['stream']==digest(root/'exp_00257/001_corpus/report.bin')
    for tag,h in result['files'].items():
        assert digest(src/(tag+'.npz'))==h
    return src,dict(f579=digest(src/'verified.json'),cpp=digest(CODE))


def schedules(r):
    original=release(r['Local'],r['Local512'],r['History_calls'])
    calls={k:original[k] for k in OLD}
    gap=(r['Local512']-r['Local96']).reshape(-1,16,32)
    visible=(r['V512']-r['V96'])[::4]
    previous=np.concatenate((visible[:,None],gap[:,:-1]),1)
    suffix=previous[:,:,::-1].cumsum(2).max(2)
    e=r['FullVotes']
    hit=(e[:,:,2]>0)&(e[:,:,5]==e[:,:,1])&(r['Local512'].reshape(-1,512)>=8)
    match=np.zeros_like(calls['Four'])
    match[:,1:]=hit.reshape(-1,16,32).any(2)[:,:-1]
    alarms=dict(Suffix=suffix>=4,Lower=suffix>=2,FullBlock=previous.sum(2)>=4,
                Match=match,Either=match|(suffix>=4),HalfBit=suffix>=.5)
    for k,yes in alarms.items():
        calls[k]=calls['Four']|(calls['Original']&yes)
    return calls


def evaluate(lib,r,controls=False):
    calls=schedules(r)
    raw={}
    for k in (OLD if controls else (*OLD,*RULES)):
        take=calls[k]
        forecast=issue(r['Local'],r['Local96'],r['Tree'],take.reshape(-1,4))
        if k=='Never':
            forecast=r['Local']
        with_votes=np.stack([estimate(lib,y,e)[0] for y,e in
                             zip(forecast.reshape(-1,512),r['FullVotes'])])
        guard=mix(r['Anchor'],with_votes,.05,512)[0]
        if k in OLD:
            np.testing.assert_array_equal(take,r[k+'Calls'])
            np.testing.assert_array_equal(guard,r[k])
        raw[k]=guard
        raw[k+'Calls']=take
    return raw
