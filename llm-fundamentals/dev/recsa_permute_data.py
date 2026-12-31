"""F579. Exchange adjacent visible blocks before an arbitrary target span."""
import numpy as np
from recsa_defer_data import release,issue,NAMES,TRIPLE
from recsa_echo_index import estimate,recall
from recsa_nested_mix import mix
from subword_common import digest,load,fingerprint

START=1146880
H=15873
COUNT=1536
WIDTH=4224
eq=np.testing.assert_array_equal


def inputs(root,cfg):
    for num,suffix in [(567,'tape'),(575,'defer')]:
        path=root/f'exp_{num:05d}'/('001_'+suffix)
        info=load(path/'verified.json')
        assert info==load(path/'scores.json') and info['setup']==digest(path/'setup.json')
        cfg['f'+str(num)]=digest(path/'verified.json')
    src=root/'exp_00257/001_corpus'
    data=np.fromfile(src/'report.bin',dtype='<u2')
    cfg['stream']=digest(src/'report.bin')
    assert cfg['stream']==load(src/'verified.json')['splits']['report']['sha']
    assert fingerprint(data)==load(root/'exp_00567/001_tape/setup.json')['streams']['source']['Stories']
    assert START-32*512-H-128>=32768+2048*512 and START+COUNT*512<=len(data)
    return data


def blocks(text,pilot=False):
    if pilot:
        first=START-32*512
        phase=12*np.arange(32)
    else:
        first=START
        rng=np.random.default_rng(5791)
        phase=np.concatenate([rng.permutation(384) for _ in range(4)])
        eq(np.bincount(phase),4)
    n=len(phase)
    center=first+512*np.arange(n)
    x=text[center[:,None]+np.arange(-H,512)]
    row=np.arange(n)[:,None]
    start=H+phase-WIDTH
    assert start.min()>0 and start.max()+128<=15744
    sections=start[:,None]+np.arange(WIDTH)
    segment=x[row,sections]
    swap=x.copy()
    swap[row,sections]=np.roll(segment,128,axis=1)
    blank=swap.copy()
    blank[row,sections[:,:128]]=text[center[:,None]-H+np.arange(-128,0)]
    eq(swap[row,sections[:,:128]],x[row,H+phase[:,None]+np.arange(-128,0)])
    eq(blank[:,-1024:],swap[:,-1024:])
    eq(swap[row,H+phase[:,None]+np.arange(128)],x[row,H+phase[:,None]+np.arange(128)])
    assert np.all(np.any(swap[row,sections[:,:128]]!=blank[row,sections[:,:128]],axis=1))
    assert np.all(np.diff(center+phase)>=128)
    return dict(Interrupted=swap,Removed=blank,Intact=x),phase


def predict(lib,r,x):
    f=np.pad(x,((0,0),(530,0)),constant_values=65535)
    def votes(h):
        return np.stack([recall(lib,row,H+530,512,h) for row in f])
    near,long=votes(512),votes(16384)
    def copy(y,event):
        return np.stack([estimate(lib,a,b)[0] for a,b in zip(y.reshape(-1,512),event)])
    anchor=copy(r['Local512'],near)
    out=dict(Anchor=anchor,NearVotes=near,FullVotes=long)
    calls=release(r['Local'],r['Local512'],r['History_calls'])
    for k in NAMES:
        take=calls[k]
        history=issue(r['Local'],r['Local96'],r['Tree'],take.reshape(-1,4))
        if k=='Original':
            eq(history,r['History'])
        if k=='Never':
            history=r['Local']
        guard=mix(anchor,copy(history,long),.05,512)[0]
        assert (guard-anchor).cumsum(1).max()<=-np.log2(.95)+1.e-8
        out.update({k:guard,k+'Calls':take})
    return out
