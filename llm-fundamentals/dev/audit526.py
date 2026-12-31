"""F526. CPU-only check of features, every rank, and paired comparisons."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load

eq = np.testing.assert_array_equal


def bins(keys,lex):
    left = keys[:,:24]
    def lookup(field):
        return np.pad(lex[field],(0,1))[left]
    paragraph = lookup('both').any(1)|(lookup('end')[:,:-1]&lookup('start')[:,1:]).any(1)
    return np.ravel_multi_index([paragraph,(left==10000).any(1),(keys[:,24:]==10000).any(1)],(2,2,2))


def support(out,raw,score,f441,f452,f522):
    log = np.load(out/'training.npz')
    info = score['training']
    assert info['log']==digest(out/'training.npz')
    eq(log['rates'],np.load(f522/'training.npz')['rates'])
    eq(log['levels'],info['validation'])
    assert log['history'].shape==(4096,2) and np.isfinite(log['history']).all()
    steps = [512,2048,4096]
    assert steps[np.argmin(log['levels'][1:,0])]==info['checkpoint']
    assert [digest(out/f'prior-{i}.pt') for i in steps]==info['weights']
    assert np.isfinite(raw['bank']).all() and np.isfinite(raw['train_score']).all()
    lex = dict(np.load(f441/'pairs.npz'))
    views = np.load(f522/'lists.npz')['key'][:65536]
    train = bins(views.reshape(-1,48),lex).reshape(65536,8)
    eq(train,raw['train_feature'])
    z = raw['train_score'].astype(float)
    means = np.array([z[train==i].mean() if (train==i).any() else z.mean() for i in range(8)])
    np.testing.assert_allclose(means,raw['means'],rtol=0,atol=1.e-12)
    src = np.load(f452/'outputs.npz')
    x,extra = src['ids'][:,0,:],src['text']
    groups = []
    for i,k in enumerate(src['insert']):
        seq = np.concatenate([x[i,:k],extra[i],x[i,k:]])
        l,r = raw['borders'][i:i+2]
        ids = seq[raw['positions'][l:r,None]+np.r_[-24:0,1:25]]
        groups.append(bins(np.where(lex['labels'][ids]>0,10000,ids),lex))
    eq(raw['feature'],np.concatenate(groups))
    true = raw['positions']==np.repeat(raw['cue'],np.diff(raw['borders']))
    for i,binrow in enumerate(score['bins']):
        inside = raw['feature']==i
        assert binrow==dict(id=i,train=(train==i).sum(),mean=raw['means'][i],
                           bank=inside.sum(),cue=(inside&true).sum())


def audit(raw,old,bank,label,expected,draws):
    ranks = raw[label]
    joint = None
    if label.endswith('Full'):
        ids = [np.arange(a,b) for a,b in zip(raw['borders'],raw['borders'][1:])]
        arm = label[:-4]
        remote = bank[arm+'_remote'].astype(float)/.07
        cos = [remote[x] for x in ids]
    else:
        ids = old[label+'_ids']
        cos = old[label+'_original']
        joint = ids[np.arange(384),(cos+old[label+'_joint']).argmax(1)]
    bias = raw['means'][raw['feature']]
    for i,(ix,z) in enumerate(zip(ids,cos,strict=True)):
        prior = raw['bank'][ix]
        rot = prior[(np.arange(len(ix))-len(ix)//2)%len(ix)]
        order = np.stack([z,z+prior,prior,z+rot,z+bias[ix]])
        eq(ranks[:,i],ix[np.argsort(-order,axis=1,kind='stable')[:,:8]])
    hi = raw['positions'][ranks]
    near = (hi>>3)==(raw['cue'][None,:,None]>>3)
    base = near[0,:,0]
    key = near[1,:,0]
    def check_delta(name,hit):
        d = key.astype(int)-hit
        packed = np.r_[d[:48]+d[48:96],d[96:144]+d[144:192],d[192:288]+d[288:]]
        eq(expected['change'][name],[d.sum(),*np.percentile(packed[draws].sum(1),[2.5,97.5])])
    for i,name in enumerate(('Original','Key','Alone','Displaced','Simple')):
        ok = near[i,:,0]
        assert expected[name]==dict(hits=ok.sum(),exact=(hi[i,:,0]==raw['cue']).sum(),
            eight=near[i].any(1).sum(),oracle=(ok&raw['oracle']).sum(),
            gained=(ok&~base).sum(),lost=(~ok&base).sum(),shared=(ok&base).sum())
        if i!=1:
            check_delta(name,ok)
    if joint is not None:
        hit = raw['positions'][joint]//8==raw['cue']//8
        check_delta('Joint',hit)
        assert expected['joint']==hit.sum() and expected['same_joint']==(hit&key).sum()
        assert expected['joint_recoveries']==(hit&key&~base).sum()


def main(out,f257,cache,f228,f242,f441,f452,f514,f520,f522):
    score = load(out/'verified.json')
    assert score==load(out/'scores.json') and score['setup']==digest(out/'setup.json')
    setup = load(out/'setup.json')
    for n,folder in zip((257,228,242,441,452,514,520,522),(f257,f228,f242,f441,f452,f514,f520,f522)):
        assert setup['f'+str(n)]==digest(folder/'verified.json')
    assert score['raw']==digest(out/'outputs.npz')
    raw = dict(np.load(out/'outputs.npz'))
    old = dict(np.load(f522/'outputs.npz'))
    for label in ('positions','borders','cue','oracle','swap'):
        eq(raw[label],old[label])
    support(out,raw,score,f441,f452,f522)
    draws = np.random.default_rng(5222).integers(192,size=(5000,192))
    with np.load(f520/'outputs.npz') as bank:
        for label,expected in score['summary'].items():
            audit(raw,old,bank,label,expected,draws)
    d = score['summary']['HardGroup']['change']['Original']
    decision = 'negative' if d[0]<20 else 'inconclusive' if d[1]<=0 else 'success'
    assert decision==score['decision']
    print('F526 CPU audit passed',decision)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
