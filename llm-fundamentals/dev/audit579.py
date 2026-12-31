"""F579. Reorder original offsets, check exact reads and reconstruct mixture evidence."""
from pathlib import Path
import sys
import numpy as np
from audit257 import load,digest
from audit564 import price
from audit569 import eq,near,independent
from audit574 import posterior,joint,TRIPLE
from audit575 import NAMES,calls


def material(text,tag,phase):
    x=[]
    for i,offset in enumerate(phase):
        t=1146880+512*i
        begin=t-15873
        cut=t+offset
        a,b=cut-128,cut-4224
        source=text[a:cut] if tag=='Interrupted' else text[begin-128:begin]
        if tag=='Intact':
            row=text[begin:t+512]
        else:
            row=np.concatenate([text[begin:b],source,text[b:a],text[cut:t+512]])
        eq(row[15873+offset:15873+offset+128],text[cut:cut+128])
        x.append(row)
    return np.stack(x)


def verify(out,text,tag,phase,doc):
    path=out/(tag+'.npz')
    assert digest(path)==doc['files'][tag]
    f=dict(np.load(path))
    eq(f['phase'],phase)
    eq(f['end'],512)
    x=material(text,tag,phase)
    price(f,x,f['end'])
    for i,row in enumerate(x):
        padded=np.r_[np.full(530,65535,dtype='u2'),row]
        for key,h in [('NearVotes',512),('FullVotes',16384)]:
            eq(f[key][i],independent(padded,16403,512,h))

    def cut(y):
        return np.stack([row[j:j+128] for row,j in zip(y,phase)])
    anchor=posterior(f['Local512'].reshape(-1,512),f['NearVotes'])
    near(anchor,f['Anchor'])
    short=f['Local']
    vote=joint(f['Local96'],f['Tree'],.5,32)[0]
    rows={'Anchor':cut(f['Anchor']).mean(1)}
    left=np.clip(f['address']//8*8-60,0,15616)
    pos=15873+np.arange(0,512,32)
    a=(15873+phase-4224)[:,None]
    eligible=(pos>=a+4224)&(pos<a+4352)&(left<a+128)&(left+128>a)
    for k,use in zip(NAMES,calls(f)):
        eq(use,f[k+'Calls'])
        active=np.where(use.reshape(-1,4).repeat(32,1),vote,short)
        alt=joint(short,active,.125,128)[0].reshape(-1,512)
        y=joint(anchor,posterior(alt,f['FullVotes']),.05,512)[0]
        near(y,f[k])
        rows[k]=cut(f[k]).mean(1)
        rows[k+'Calls']=use.sum(1)
        delta=cut(f['Never']-f[k])
        extra=cut(f[k]-f['Anchor'])
        m=doc['table'][tag][k]
        near([y.mean(),rows[k].mean(),cut(use.repeat(32,1)).mean(),extra.max(),extra.sum(1).max()],
             [m['whole'],m['cost'],m['coverage'],m['peak'],m['worst']])
        assert m['harm']==(extra.sum(1)>1.e-10).sum()
        assert m['calls']==use.sum() and m['total']==use.size
        if tag=='Interrupted':
            assert m['contact']==np.any(use&eligible,axis=1).sum()
        near(m['by32'],[v.mean() for v in np.split(delta,4,axis=1)])
        near(m['byphase'],[delta[(phase>=j)&(phase<j+96)].mean() for j in range(0,384,96)])
    print('F579 verified all prices, occurrences and contacts',tag,flush=True)
    return rows


def audit(out,root):
    doc=load(out/'verified.json')
    assert doc==load(out/'scores.json') and doc['setup']==digest(out/'setup.json')
    rng=np.random.default_rng(5791)
    phase=np.concatenate([rng.permutation(np.arange(384)) for _ in range(4)])
    path=root/'exp_00257/001_corpus/report.bin'
    assert digest(path)==load(out/'setup.json')['stream']
    text=np.fromfile(path,dtype='<u2')
    a,b,c=[verify(out,text,t,phase,doc) for t in TRIPLE]
    idx=np.random.default_rng(5792).integers(1536,size=(5000,24),dtype='i4')
    ref=a['Never']-a['Original']-b['Never']+b['Original']
    for k,case in doc['cases'].items():
        ga=a['Never']-a[k]
        gb=b['Never']-b[k]
        diff=dict(gain=ga,removed=gb,specific=ga-gb,reference=ref,margin=ga-gb-.8*ref,
                  budget=c['OriginalCalls']/4-c[k+'Calls'],intact=c['Anchor']-c[k],pace=a['Pace']-a[k])
        ci=case['ci']
        for key,v in diff.items():
            x=np.stack([np.roll(v,-j) for j in range(64)]).mean(0)
            near(ci[key],[v.mean(),*np.quantile(x[idx].mean(1),[.025,.975])],1.e-10)
        chosen=np.minimum(ci['gain'],ci['specific'])
        main='negative' if chosen[0]<.005 else 'success' if chosen[1]>0 else 'inconclusive'
        margins=np.min([ci['margin'],ci['budget'],np.array(ci['intact'])+.002],0)
        ok=main!='negative' and margins[0]>=0 and ci['reference'][0]>0
        sure=main=='success' and margins[1]>=0 and ci['reference'][1]>0
        assert case['decision']==main
        assert case['deployment']==('negative' if not ok else 'success' if sure else 'inconclusive')
    print('F579 decisions and circular intervals passed')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:3]))
