"""F428 CPU self-audit from archived arrays. No language model or adapter."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit418 import arrays,same,costs,controls,check_intervals


def language(out,p,cfg,s,gate):
    previous=arrays(p[258]/'updates.npz')
    here=arrays(out/'updates.npz')
    assert cfg['starts']['4281']!=cfg['starts']['2581']
    assert s['reader']==load(out/'reader.json')
    assert s['reader']['log']==digest(out/'updates.npz')
    assert s['reader']['weights']==digest(out/'terminal.pt')
    for k in ('order','rates'):
        np.testing.assert_array_equal(previous[k],here[k])
    n=(p[257]/'train.bin').stat().st_size//2
    order=np.random.default_rng(2581).permutation((n-1)//1024)[:48421*8]
    np.testing.assert_array_equal(order,here['order'].ravel())
    t=np.arange(1.,48422.)
    v=np.where(t<=1000,t/1000,.55+.45*np.cos(np.pi*(t-1000)/47421))*.0005
    np.testing.assert_allclose(v,here['rates'],atol=1e-10,rtol=1e-7)
    assert here['log'].shape==(48421,2) and np.isfinite(here['log']).all()
    text=arrays(out/'text.npz')
    assert text['cost'].shape==(256,1024) and text['pred'].max()<10000
    same(text['cost'].mean(),gate['general']['B'])
    same(arrays(p[258]/'predictions.npz')['cost'].mean(),gate['general']['A'])
    same(gate['general']['B']-gate['general']['A'],gate['difference']['text'])
    assert gate['passed'] and max(abs(v) for v in gate['difference'].values())<.05
    assert gate['pilot']['B']>=.02
    assert gate['scale']['BB']==gate['scale']['SplitB']==[1.,1.]
    assert all(v[1]==1. and v[0]>0 for v in gate['scale'].values())


def main(out,root):
    cfg,s,gate=[load(out/name) for name in ('setup.json','verified.json','qualification.json')]
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    assert s['gate']==digest(out/'qualification.json')
    for k,h in s['raw'].items():
        assert h==digest(out/(k+'.npz'))
    p={257:root/'exp_00257/001_corpus',258:root/'exp_00258/001_dense',
       418:root/'exp_00418/001_bridge',424:root/'exp_00424/001_anchor'}
    for i in p:
        assert digest(p[i]/'verified.json')==cfg[f'f{i}']
    language(out,p,cfg,s,gate)
    d=arrays(p[418]/'inputs.npz')
    assert digest(p[418]/'inputs.npz')==load(p[418]/'verified.json')['raw']['inputs']
    rng=np.random.default_rng(3793)
    for epoch in d['steps'].reshape(4,-1):
        np.testing.assert_array_equal(epoch,rng.permutation(262144))
    assert set(s['training'])=={'BB','AB','BA','WB','TreeB','SplitB'}
    for k,v in s['training'].items():
        assert v['log']==digest(out/(k+'.npy')) and v['weights']==digest(out/(k+'.pt'))
        assert v['steps']==4096 and v['final']!=cfg['initial']
        a=np.load(out/(k+'.npy'))
        assert a.shape==(4096,2) and np.isfinite(a).all()
        same(v['epochs'],a.astype('f8').reshape(4,-1,2).mean(1))
    assert s['training']['SplitB']['messages']==load(p[418]/'verified.json')['training']['Split']['messages']
    x=d['report']
    y=np.column_stack([x[:,16:24],x[:,32:]])
    groups,active,mask,absent=controls(x[:,:16],y[:,:8],d)
    strict=mask.all(1)
    old={'AA':(418,'Pool'),'WA':(424,'WR'),'TreeA':(424,'Tree'),
         'SplitA':(418,'Split'),'FullA':(418,'Full'),'TailA':(418,'Tail')}
    direct,changed={},{}
    for k,a in s['summary'].items():
        if k in old:
            i,name=old[k]
            path=p[i]/(name+'.npz')
            assert digest(path)==load(p[i]/'verified.json')['raw'][name]
        else:
            path=out/(k+'.npz')
        data=arrays(path)
        original,exchange,_=[costs(data,label,y) for label in ('direct','ending','exchange')]
        direct[k]=original
        changed[k]=exchange[:,:8]
        early=original[:,:8]
        same(a['first'],early[:,0].mean())
        same(a['immediate'],early.mean())
        same(a['delayed'],original[:,8:].mean())
        same(a['strict'],early[strict].mean())
        same(a['matching'],changed[k][active].mean()-early[active].mean())
        same(a['neither'],changed[k][absent].mean()-early[absent].mean())
    for key in ('Full','Tail'):
        same(direct[key+'B'][:,:8].mean()-direct[key+'A'][:,:8].mean(),gate['difference'][key])
    story,cluster={},{}
    for k in ('BA','AB','SwapA','SwapB'):
        recipient=k[-1]
        for field,name in [('own',recipient),('W','W'),('tree','Tree'),('split','Split')]:
            difference=direct[name+recipient]-direct[k]
            story[k,field]=(difference[:,:8].mean(1),np.ones(len(x)))
            if field=='own':
                story[k,'strict']=(difference[:,:8].mean(1)*strict,strict.astype(float))
                story[k,'delayed']=(difference[:,8:].mean(1),np.ones(len(x)))
        delta=changed[k]-direct[k][:,:8]
        for field,m in [('ending',np.ones_like(absent)),('neither',absent)]:
            cluster[k,field]=([delta[g][m[g]].sum() for g in groups],
                              [m[g].sum() for g in groups])
    check_intervals(s['effects'],story,len(x),4182)
    check_intervals(s['effects'],cluster,len(groups),4183)
    for key,pair in [('decision',('BA','AB')),('frozen',('SwapA','SwapB'))]:
        yes=clear=True
        for k in pair:
            a=s['effects'][k]
            yes &= a['own']['mean']>=-.02 and a['neither']['mean']>0
            yes &= min(a[j]['mean'] for j in ('W','ending'))>=.02
            clear &= a['own']['ci95'][0]>-.02 and a['neither']['ci95'][0]>0
            clear &= min(a[j]['ci95'][0] for j in ('W','ending'))>0
        assert s[key]==('negative' if not yes else 'success' if clear else 'inconclusive')
    print('F428 schedules, reader qualification, sample logits, losses and decisions verified',
          s['decision'],s['frozen'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
