"""F349. CPU verification of frozen votes, full-score ranks, interpolation and clustered intervals."""
from pathlib import Path
import sys
import numpy as np

from audit257 import load,digest
from audit339 import unpack

EQ=np.testing.assert_array_equal
METHODS=('Float','Packed','Beam','Literal')
GRID=[0.,.001,.005,.01,.02,.05,.10,.20]


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)


def continuous(wire,center):
    x=wire.view('<f2').reshape(len(wire),512).astype('f8')-center
    return x/np.sqrt(np.sum(x*x,axis=1,keepdims=True))


def product(q,wire,book):
    seq=(np.unpackbits(wire,axis=1,bitorder='little').reshape(len(wire),32,12)@(1<<np.arange(12)))
    for j,part in enumerate(book.astype(float)):
        field=q[:,j*16:(j+1)*16]
        cost=(part**2).sum(1)
        for start in range(0,len(q),512):
            sl=slice(start,start+512)
            winner=np.argmin(cost-2*(field[sl]@part.T),axis=1)
            EQ(winner,seq[sl,j])


def complete(q,bank,chosen):
    """Prove a complete ranking by counting all rows before the final selected pair."""
    assert chosen.shape==(len(q),10)
    assert chosen.min()>=0 and chosen.max()<len(bank)
    assert (np.diff(np.sort(chosen,axis=1),axis=1)>0).all()
    keys=np.arange(len(bank))
    for i in range(0,len(q),128):
        sl=slice(i,i+128)
        ids=chosen[sl]
        scores=q[sl]@bank.T
        keep=np.take_along_axis(scores,ids,axis=1)
        assert np.isfinite(scores).all()
        assert ((np.diff(keep,axis=1)<0)|
                ((np.diff(keep,axis=1)==0)&(np.diff(ids,axis=1)>0))).all()
        last=keep[:,9:10]
        count=(scores>last).sum(1)+((scores==last)&(keys<=ids[:,9:10])).sum(1)
        assert np.all(count==10)


def trace(q,bank,z,tree):
    for start in range(0,len(q),64):
        sl=slice(start,start+64)
        batch=q[sl]
        on=np.ones((len(batch),1),int)
        offset=0
        for depth in range(15):
            test=np.repeat(on*2,2,axis=1)
            test[:,1::2]+=1
            nxt=offset+test.shape[1]
            EQ(z['visits'][sl,offset:nxt],test)
            offset=nxt
            value=np.einsum('ij,ikj->ik',batch,tree['summary'][test-2])
            on=np.take_along_axis(test,(-value).argsort(axis=1,kind='stable')[:,:16],axis=1)
        assert offset==382
        leaf=tree['layout'][on-32768].reshape(len(batch),48)
        EQ(z['leaves'][sl],leaf)
        sorted_ids=np.sort(leaf,axis=1)
        assert (np.diff(sorted_ids,axis=1)>0).all()
        sim=np.einsum('ij,ikj->ik',batch,bank[sorted_ids])
        EQ(z['Beam'][sl],np.take_along_axis(sorted_ids,(-sim).argsort(axis=1,kind='stable')[:,:10],axis=1))


def numerator(data,records,values,query,answer):
    order=np.lexsort(records.T)
    EQ(order,data['order'])
    keys=records[order]
    label=np.column_stack((values,values[np.random.default_rng(3491).permutation(len(values))]))
    literal=label[order]
    votes=np.empty((len(query),2))
    for i,(depth,a,b) in enumerate(data['Literal']):
        assert 0<=depth<=16 and 0<=a<b<=len(records)
        if depth:
            sub=query[i,-depth:]
            EQ(keys[a,-depth:],sub)
            EQ(keys[b-1,-depth:],sub)
            assert not a or np.any(keys[a-1,-depth:]!=sub)
            assert b==len(keys) or np.any(keys[b,-depth:]!=sub)
        else:
            assert a==0 and b==len(records)
        if depth<16:
            assert not (keys[a:b,-depth-1]==query[i,-depth-1]).any()
        votes[i]=np.count_nonzero(literal[a:b]==answer[i],axis=0)/(b-a)
    close(votes,data['votes_Literal'])
    for k in METHODS[:3]:
        close((label[data[k]]==answer[:,None,None]).sum(1)/10,data['votes_'+k])


def audit_partition(z,data,pilot,records,values,bank,continuous_bank,center,book,tree,p):
    idx=slice(0,512) if pilot else slice(512,8704)
    trials=data['trials'][idx]
    row=data['arrival'].ravel()[trials]
    text=data['windows'][row]
    EQ(z['quartets'],trials//4-(0 if pilot else 128))
    close_trial=z['cost']
    assert close_trial.shape==(len(text),32) and np.isfinite(close_trial).all()
    if pilot:
        close(close_trial.mean(),load(p/'setup.json')['pilot']['suffix'])
    else:
        ref=np.load(p/'results-Suffix.npz')
        EQ(z['pred'],ref['pred'])
        close(close_trial,ref['cost'])
    answers=text[:,160:192:8].reshape(-1)
    queries=np.lib.stride_tricks.sliding_window_view(text,16,axis=1)[:,144:176:8].reshape(-1,16)
    EQ(z['targets'],answers)
    EQ(z['observed'],queries)
    query=continuous(z['wire'],center)
    product(query,z['query'],book)
    complete(query,continuous_bank,z['Float'])
    print('Checked full continuous search',len(query),flush=True)
    compressed=unpack(z['query'],book)
    complete(compressed,bank,z['Packed'])
    print('Checked full packed search',len(query),flush=True)
    trace(compressed,bank,z,tree)
    numerator(z,records,values,queries,answers)
    return close_trial[:,::8].ravel()


def loss(raw,rate,ratio):
    return raw-np.log2(1-rate+rate*ratio*np.exp2(raw))


def select(raw,z,choice):
    rates={}
    assert choice['grid']==GRID
    for k in METHODS:
        curve=[loss(raw,w,z['votes_'+k][:,0]).mean() for w in GRID]
        close(curve,choice['curves'][k])
        rates[k]=GRID[curve.index(min(curve))]
    rates['Beam']=rates['Packed']
    assert rates==choice['weights']
    return rates


def statistics(ref,raw,z,rate,draw):
    order=np.argsort(z['quartets'],kind='stable')
    def check(x,c):
        blocks=x.reshape(-1,4)[order].reshape(2048,16).mean(1)
        mean=blocks[draw].mean(1)
        close(c['estimate'],x.mean())
        close(c['ci95'],np.percentile(mean,[2.5,97.5]))
    fields=dict(Reader=raw)
    close(raw.mean(),ref['reader'])
    for name in METHODS:
        row=ref['arms'][name]
        close(row['weight'],rate[name])
        a,b=[loss(raw,rate[name],m) for m in z['votes_'+name].T]
        fields[name]=a
        fields[name+'Permuted']=b
        close([a.mean(),b.mean()],[row['bits'],row['permuted']])
        check(raw-a,row['gain'])
        check(raw-b,row['permuted_gain'])
        check(b-a,row['over_permuted'])
    for name in ('Beam','Literal','Float'):
        check(fields[name]-fields['Packed'],ref['compare'][name])
    check((raw-fields['Beam'])-.7*(raw-fields['Packed']),ref['compare']['retained'])
    for name,low,high in [('short',0,1),('middle',2,3),('long',4,16),('exact',16,16)]:
        take=(z['Literal'][:,0]>=low)&(z['Literal'][:,0]<=high)
        row=ref['groups'][name]
        assert take.sum()==row['count']
        if take.any():
            for k,x in fields.items():
                close(row['bits'][k],x[take].mean())
        else:
            assert not row['bits']


def decision(r):
    main=r['selected']['arms']['Packed']
    a,b=main['gain'],main['over_permuted']
    fail=main['weight']<=0 or a['estimate']<.005 or b['estimate']<=0
    valid=min(a['ci95'][0],b['ci95'][0])>0
    tag='negative' if fail else 'success' if valid else 'inconclusive'
    label='untested'
    if tag=='success':
        keep=r['selected']['compare']['retained']
        label='negative' if keep['estimate']<0 else 'inconclusive' if keep['ci95'][0]<0 else 'success'
    assert r['decision']==tag and r['retention']==label


def main(out,root):
    cfg=load(out/'setup.json')
    r=load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    for name,h in cfg['code'].items():
        assert digest(Path(__file__).with_name(name+'.py'))==h
    for k,h in [('store',cfg['bank']),('pilot',cfg['pilot']),('report',r['raw'])]:
        assert digest(out/(k+'.npz'))==h
    p={i:root/f'exp_{i:05d}'/('001_'+s) for i,s in [(257,'corpus'),(286,'keyrate'),(310,'breadth'),
                                                       (339,'indexscale'),(342,'resume')]}
    for i,folder in p.items():
        assert digest(folder/'verified.json')==cfg['f'+str(i)]
    values=np.load(out/'store.npz')['values']
    stream=np.fromfile(p[257]/'report.bin','<u2',count=16*98304+1)
    EQ(values,stream[16::16])
    source=stream[:-1].reshape(98304,16)
    center=np.load(p[310]/'Synopsis.npz')['center']
    continuous_bank=continuous(np.load(out/'store.npz')['wire'],center)
    packets=np.load(p[339]/'messages.npz')['codes']
    book=np.fromfile(p[286]/'Synopsis-Fit384-dict.f16','<f2').reshape(32,4096,16)
    bank=unpack(packets,book)
    product(continuous_bank,packets,book)
    print('Checked all stored packets',flush=True)
    panel=dict(np.load(p[342]/'panel.npz'))
    assert np.unique(panel['arrival']).size==8704
    with np.load(p[339]/'Grouped98304.npz') as f:
        tree={k:f[k] for k in ('layout','summary')}
    data=[]
    for k in ('pilot','report'):
        z=dict(np.load(out/(k+'.npz')))
        cost=audit_partition(z,panel,k=='pilot',source,values,bank,continuous_bank,center,book,tree,p[342])
        data.append((z,cost))
    pilot,pilot_cost=data[0]
    rates=select(pilot_cost,pilot,cfg['choices'])
    report,raw=data[1]
    for name in METHODS:
        x=report['votes_'+name]
        close(r['votes'][name]['any'],np.count_nonzero(x,axis=0)/len(x))
        close(r['votes'][name]['share'],x.mean(0))
    draw=np.random.default_rng(3492).integers(2048,size=(5000,2048),dtype='i4')
    statistics(r['selected'],raw,report,rates,draw)
    statistics(r['fixed'],raw,report,{k:.01 for k in METHODS},draw)
    decision(r)
    print('Independent checks passed for keys, routes, ranks, votes, controls, losses and intervals',r['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
