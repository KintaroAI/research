"""F551. Reconstruct both distributions from frozen parameters, states and archived scores."""
from pathlib import Path
import sys

import numpy as np
import torch
from audit257 import digest,load
from audit524 import predict,feature_rows,replay
from audit544 import head

eq=np.testing.assert_array_equal
METHODS=dict(Found='FoundCombine',Original='Reference',Forced='ForcedCombine',
             Words='FoundWords',Exact='Exact')


def readweights(path):
    return {k:v.numpy().astype(float) for k,v in
            torch.load(path,map_location='cpu',weights_only=True).items()}


def validate(out,root):
    torch.set_num_threads(1)
    report=load(out/'scores.json')
    assert report==load(out/'verified.json') and digest(out/'setup.json')==report['setup']
    assert digest(out/'outcomes.npz')==report['raw']
    raw=dict(np.load(out/'outcomes.npz'))
    source=dict(np.load(root/'exp_00478/001_lexbank/sources.npz'))
    mem=np.vstack((source['active'][:,:128],source['fill']))
    ptr=root/'exp_00544/001_pointer'
    old=np.load(ptr/'pred.npz')
    eq(raw['recent'],old['Recent'])
    h,entropy=old['hidden'],old['entropy']
    checkpoint=load(ptr/'verified.json')['training']['Pointer']['best']
    p=readweights(ptr/f'Pointer-{checkpoint}.pt')
    e=readweights(root/'exp_00258/001_dense/terminal.pt')['table.weight'][:10000]
    table=np.vstack((e/np.linalg.norm(e,axis=1,keepdims=True),np.zeros(256)))
    prior=root/'exp_00524/001_utility'
    net=readweights(prior/'Utility.pt')
    stats=np.load(prior/'training.npz')
    orig=np.load(root/'exp_00545/001_interaction/outputs.npz')
    choices=np.load(root/'exp_00548/001_admitted/outputs.npz')
    matched=[]
    for b in (0,1):
        k=np.load(root/f'exp_00478/001_lexbank/b{b}-keys.npz')
        keys,q=[k[n].astype(float) for n in ('key','v')]
        v=q/np.linalg.norm(q,axis=1,keepdims=True)
        keys/=np.linalg.norm(keys,axis=1,keepdims=True)
        records=source['bank'][b]
        ids=source['ask'][b]
        text=source['active'][ids,224:352]
        sl=slice(3072*b,3072*(b+1))
        pairs=[]
        for family in ('Fold','Rare'):
            for name,target in METHODS.items():
                pre=f'{family}_{name}_'
                f=orig if name=='Original' else choices
                idx=f[family+f'_{b}_'+target][:,:2]
                eq(idx,raw[pre+'ids'][sl])
                eq(records[idx]==ids[:,None],raw[pre+'match'][sl])
                pairs.append(idx)
                cosine=np.sum(keys[idx]*v[:,None],axis=-1)
                fm=feature_rows(dict(observed=raw[pre+'price'][sl],reference=raw['reference'][sl],cosine=cosine))
                w=predict(net,np.clip((fm-stats['mean'])/stats['scale'],-8.,8.))
                np.testing.assert_allclose(w,raw[pre+'prior'][sl],atol=1e-11)
                views=raw[pre+'views'][sl]
                eq(views[:,0],raw['recent'][sl])
                np.testing.assert_allclose(replay(w,views),raw[pre+'Shared'][sl],atol=1e-10,rtol=0)
                for g in np.arange(3072).reshape(-1,128):
                    j=g+b*3072
                    seq=text[g]
                    words=mem[records[idx[g]]]
                    gate,attention=head(p,table,h[j],entropy[j],seq[:,95:-1],words,cosine[g])
                    copy=(attention*(seq[:,96:,None]==words.reshape(128,1,256))).sum(2)
                    value=-np.log2((1-gate)*np.exp2(-raw['recent'][j])+gate*copy)
                    np.testing.assert_allclose(gate,raw[pre+'gate'][j],atol=5e-6,rtol=2e-5)
                    np.testing.assert_allclose(value,raw[pre+'Pointer'][j],atol=7e-5,rtol=0)
                print('Replayed both distributions',b,pre,flush=True)
        matched.append(np.hstack(pairs))
    a=np.count_nonzero(np.diff(np.sort(np.vstack(matched),axis=1),axis=1),axis=1)+1
    work=report['work']
    assert work['views']==a.sum() and work['padded']==32*((a.reshape(-1,128).sum(1)+31)//32).sum()
    assert work['possible']==6144*2*10 and work['pointer_scores']==8192
    assert work['Shared']==[127+255+255,32+64+2*(32+96)] and work['Pointer']==[127,32]
    return report,raw,source


def results(report,raw,source):
    ix=np.empty((2,3072),int)
    for b,(q,bank) in enumerate(zip(source['ask'],source['bank'])):
        ix[1-np.isin(q,bank).astype(int),q]=b*3072+np.arange(3072)
    eq(ix,raw['pairs'])
    draw=np.random.default_rng(5511).integers(1536,size=(5000,3072),dtype='i4')
    draw+=np.repeat([0,1536],1536)
    for k,v in report['results'].items():
        family,reader=k.split('_')
        estimates={}
        labels={}
        for name,stats in v['metrics'].items():
            key=family+'_'+name+'_'
            x=estimates[name]=(raw['recent']-raw[key+reader])[ix].sum(2)/32
            eq(stats['harm'],(x<0.).sum(1))
            hit=raw[key+'match'][ix[0]]
            labels[name]=hit.any(1)
            eq(stats['addresses'],[hit[:,0].sum(),hit.any(1).sum()])
            np.testing.assert_allclose(x.mean(1),stats['savings'],atol=1e-12)
        f,e=estimates['Found'],estimates['Exact']
        d=f-e
        effects=[*d,d.mean(0),np.sign((f[1]<0).astype(int)-(e[1]<0).astype(int)),
                 (f-estimates['Original']).mean(0),(f-estimates['Forced']).mean(0)]
        columns=['present','missing','balanced','harm','original','forced']
        for key,x in zip(columns,effects):
            ci=np.percentile(x[draw].mean(1),[2.5,97.5])
            np.testing.assert_allclose(v['ci'][key],[x.mean(),*ci],atol=1e-12)
        for yes,was,tag in [(1,1,'both'),(0,0,'neither'),(0,1,'lost'),(1,0,'added')]:
            z=d[0,(labels['Found']==yes)&(labels['Exact']==was)]
            row=v['by_match'][tag]
            assert len(z)==row['n']
            np.testing.assert_allclose(row['paid'],z.sum()/3072,atol=1e-13)
            if len(z):
                np.testing.assert_allclose(row['mean'],z.mean(),atol=1e-13)
        a,m,b,h,o,u=[t.mean() for t in effects]
        minimum=.003 if family=='Fold' else .0015
        good=a>=minimum and b>=minimum/2 and m>=-.001 and h<=.02 and min(o,u)>0
        bound=all(v['ci'][j][1]>(-.002 if j=='missing' else 0.) for j in columns if j!='harm')
        assert v['decision']==('negative' if not good else 'success' if bound else 'inconclusive')
    assert report['results']['Fold_Shared']['decision']==report['decision']


if __name__=='__main__':
    assert __debug__
    results(*validate(*map(Path,sys.argv[1:])))
    print('F551 CPU audit verified all issued costs, address panels, paired effects and outcomes.')
