"""F355. CPU recount of exact ranks, labels, pilot selection, probabilities and intervals."""
from pathlib import Path
import sys
import numpy as np

from audit257 import load,digest

EQ=np.testing.assert_array_equal
GRID=[0.,.001,.005,.01,.02,.05,.1,.2]
RULES=[(k,b) for k in [10,64,256] for b in [0,20,80]]


def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-11,rtol=0)


def raw(x):
    assert x.shape==(len(x),256) and x.dtype==np.float32
    y=x.astype(float)
    return y/np.sqrt((y**2).sum(1,keepdims=True))


def ranks(bank,q,chosen,saved):
    assert chosen.shape==(len(q),256) and saved.shape==chosen.shape
    assert 0<=chosen.min() and chosen.max()<len(bank)
    assert np.all(np.diff(np.sort(chosen,axis=1),axis=1)>0)
    for start in range(0,len(q),128):
        sl=slice(start,start+128)
        found=chosen[sl]
        sim=q[sl]@bank.T
        assert np.isfinite(sim).all()
        scores=np.take_along_axis(sim,found,axis=1)
        EQ(scores,saved[sl])
        assert ((np.diff(scores,axis=1)<0)|((np.diff(scores,axis=1)==0)&
                                           (np.diff(found,axis=1)>0))).all()
        # A sorted set of 256 unique records is exhaustive above its last score/position pair.
        cutoff=scores[:,255:256]
        top=(sim>cutoff).sum(1)
        ties=((sim==cutoff)&(np.arange(len(bank))<=found[:,255:256])).sum(1)
        assert (top+ties==256).all()


def verify_part(out,src,info,store,labels,pilot):
    name=('pilot' if pilot else 'report')+'.npz'
    z=dict(np.load(out/name))
    ref=dict(np.load(src/name))
    subset=slice(0,512) if pilot else slice(512,None)
    trials=info['trials'][subset]
    ids=info['arrival'].ravel()[trials]
    text=info['windows'][ids]
    y=text[:,160::8].ravel()
    EQ(y,ref['targets'])
    EQ(ref['quartets'],trials//4-(0 if pilot else 128))
    obs=np.lib.stride_tricks.sliding_window_view(text,16,axis=1)[:,144:176:8]
    EQ(obs.reshape(-1,16),ref['observed'])
    ranks(store,raw(z['keys']),z['ids'],z['scores'])
    for i in range(0,len(y),512):
        sl=slice(i,i+512)
        matches=(labels[z['ids'][sl]]==y[sl,None,None])
        for j,(n,b) in enumerate(RULES):
            # Direct exponentials stay finite because all scores lie in [-1,1].
            scale=np.exp(b*z['scores'][sl,:n])
            w=scale/scale.sum(1,keepdims=True)
            votes=np.einsum('ij,ijk->ik',w,matches[:,:n])
            close(z['votes'][sl,j],votes)
    print('Verified full ranking and all vote rules',name,flush=True)
    return ref,z


def loss(reader,votes,weight):
    return reader-np.log2(1+weight*(votes*np.exp2(reader)-1))


def choices(config,ref,z):
    base=ref['cost'][:,::8].ravel()
    chosen=config['choices']
    assert chosen['grid']==GRID and chosen['rules']==[f'k{k}b{b}' for k,b in RULES]
    choices=[]
    for j,vals in enumerate(z['votes'].transpose(1,0,2)):
        curve=[float(loss(base,vals[:,0],w).mean()) for w in GRID]
        close(curve,chosen['costs'][j])
        choices.extend((v,w,j) for v,w in zip(curve,GRID))
    for name,limit in [('Tuned',9),('Hidden10',1)]:
        _,w,j=min(t for t in choices if t[2]<limit)
        assert chosen[name]==dict(weight=w,rule=j,policy=chosen['rules'][j])


def measures(report,setup,ref,z):
    reader=ref['cost'][:,::8].ravel()
    close(report['reader'],reader.mean())
    sample=np.random.default_rng(3492).integers(2048,size=(5000,2048),dtype='i4')
    order=np.argsort(ref['quartets'],kind='stable')
    def interval(x,v):
        blocks=x.reshape(-1,4)[order].reshape(2048,16).mean(1)
        close(v['estimate'],x.mean())
        close(v['ci95'],np.percentile(blocks[sample].mean(1),[2.5,97.5]))
    common=np.array([len(set(x)&set(y))/10 for x,y in zip(z['ids'][:,:10],ref['Float'])])
    interval(common,report['overlap'])
    depth=ref['Literal'][:,0]
    bins=dict(short=depth<2,middle=(depth>=2)&(depth<4),long=depth>=4,exact=depth==16)
    assert report['counts']=={k:int(take.sum()) for k,take in bins.items()}
    for group in ('selected','fixed'):
        for name,row in report[group].items():
            if group=='selected':
                item=setup['choices'][name]
                assert item['policy']==row['policy']
                j,w=item['rule'],item['weight']
            else:
                j=setup['choices']['rules'].index(name)
                w=.01
            assert w==row['weight']
            votes=z['votes'][:,j]
            close(row['any'],np.count_nonzero(votes,axis=0)/len(reader))
            close(row['mean'],votes.mean(0))
            a,b=[loss(reader,share,w) for share in votes.T]
            close(row['bits'],[a.mean(),b.mean()])
            interval(reader-a,row['gain'])
            interval(b-a,row['over_permuted'])
            for k,idx in bins.items():
                close(row['groups'][k],[a[idx].mean(),b[idx].mean()] if idx.any() else [])
            if group=='fixed':
                for k in ('Float','Literal'):
                    control=loss(reader,ref['votes_'+k][:,0],.01)
                    interval(control-a,row['compare'][k])
    tuned=report['selected']['Tuned']
    gain,over=tuned['gain'],tuned['over_permuted']
    if not tuned['weight'] or gain['estimate']<.005 or over['estimate']<=0:
        status='negative'
    elif gain['ci95'][0]>0 and over['ci95'][0]>0:
        status='success'
    else:
        status='inconclusive'
    assert report['decision']==status


def main(out,root):
    config=load(out/'setup.json')
    report=load(out/'verified.json')
    assert report==load(out/'scores.json') and report['setup']==digest(out/'setup.json')
    for name,h in config['code'].items():
        assert digest(Path(__file__).with_name(name+'.py'))==h
    for name,h in [('bank',config['bank']),('pilot',config['pilot']),('report',report['raw'])]:
        assert digest(out/(name+'.npz'))==h
    src=root/'exp_00349/001_votes'
    assert digest(src/'verified.json')==config['f349']
    assert digest(src/'setup.json')==load(src/'verified.json')['setup']
    assert digest(src/'report.npz')==load(src/'verified.json')['raw']
    assert digest(src/'pilot.npz')==load(src/'setup.json')['pilot']
    assert digest(src/'store.npz')==load(src/'setup.json')['bank']
    data=np.fromfile(root/'exp_00257/001_corpus/report.bin','<u2',count=98304*16+1)
    values=data[16::16]
    EQ(values,np.load(src/'store.npz')['values'])
    labels=np.column_stack((values,values[np.random.default_rng(3491).permutation(len(values))]))
    info=dict(np.load(root/'exp_00342/001_resume/panel.npz'))
    store=raw(np.load(out/'bank.npz')['keys'])
    assert len(store)==98304
    p,z=verify_part(out,src,info,store,labels,True)
    choices(config,p,z)
    r,z=verify_part(out,src,info,store,labels,False)
    measures(report,config,r,z)
    print('Verified pilot choice, chronology, scores, paired intervals and decision',report['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
