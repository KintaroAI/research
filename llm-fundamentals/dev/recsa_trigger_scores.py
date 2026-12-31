"""F521. Decisions made separately on each prefix before reading its target."""
import torch
import numpy as np

POLICIES=('Age4','Always','Equal','Trigger','Switch','Uncertain')


def decide(z,flag):
    a,b=z.double().softmax(2).unbind(1)
    mass=a[:,flag].sum(1)
    call=mass>=.10
    yes=torch.ones_like(call)
    equal=(a+b)*.5
    unsure=call & (a.amax(1)<.5)
    return [(a,~yes),(b,yes),(equal,yes),
            (torch.where(call[:,None],equal,a),call),(torch.where(call[:,None],b,a),call),
            (torch.where(unsure[:,None],equal,a),unsure)]


def smoke():
    z=torch.tensor([[[0.,0.],[2.,1.]],[[5.,-5.],[0.,2.]],[[0.,1.],[2.,0.]]])
    flag=torch.tensor([False,True])
    out=decide(z,flag)
    assert out[3][1].tolist()==[True,False,True]
    assert not out[-1][1].any()
    for p,_ in out:
        torch.testing.assert_close(p.sum(1),torch.ones(3,dtype=torch.double))
    assert verdict(True,.15,[.002,0,.002],[.05,0,.05])=='success'
    assert verdict(True,.14,[.001,0,.003],[0,0,.05])=='inconclusive'
    for cond in [(False,.1,0,0),(True,.16,0,0),(True,.1,.003,0),(True,.1,0,.06)]:
        assert verdict(*cond[:2],[cond[2]]*3,[cond[3]]*3)=='negative'


def verdict(keep,rate,overall,names):
    if not keep or rate>.15 or overall[0]>.002 or names[0]>.05:
        return 'negative'
    return 'success' if overall[-1]<=.002 and names[-1]<=.05 else 'inconclusive'


def summarize(raw,labels,flag):
    n,m=raw.shape[:2]
    tgt=torch.as_tensor(labels,dtype=torch.long,device='cuda').reshape(n*m,-1)
    views=[]
    for start in range(0,n*m,128):
        s=slice(start,start+128)
        z=torch.as_tensor(raw.reshape(n*m,2,-1)[s],device='cuda').view(torch.bfloat16)
        parts=[]
        for p,call in decide(z,flag):
            parts.append(torch.cat((call[:,None],p.argmax(1,keepdim=True),
                          p.gather(1,tgt[s]).log2()),1))
        views.append(torch.stack(parts))
    return torch.cat(views,dim=1).cpu().numpy().reshape(len(POLICIES),n,m,-1)


def score(b):
    flag=torch.as_tensor(b['flag'],device='cuda')
    result={key:{} for key in POLICIES}
    t=b['tgt']
    for c,ref in (('Gap',1),('Lead',0)):
        s=summarize(b[c],np.repeat(t[:,None],2,axis=1),flag)
        win=(s[:,:,0,2]>s[:,:,0,3])&(s[:,:,1,3]>s[:,:,1,2])
        correct=s[:,:,:,1]==t[None]
        both=correct.all(2)
        for j,key in enumerate(POLICIES):
            result[key][c]=dict(pairs=int(win[j].sum()),kept=int((win[j]&win[ref]).sum()),
                       first=int(correct[j].sum()),both=int(both[j].sum()),
                       kept_both=int((both[j]&both[ref]).sum()),calls=int(s[j,:,:,0].sum()))
    assert result['Age4']['Lead']['pairs']==295 and result['Always']['Gap']['pairs']==88
    actual=b['target']
    names=b['flag'][actual]
    s=summarize(b['ordinary'],actual,flag)
    loss=-s[:,:,:,2]
    sel=np.random.default_rng(5211).integers(120,size=(5000,120))
    def interval(delta,mask):
        count=mask.sum(1)
        total=(delta*mask).sum(1)
        u=total[sel].sum(1)/count[sel].sum(1)
        return [float(total.sum()/count.sum()),*np.quantile(u,[.025,.975]).tolist()]
    for i,arm in enumerate(POLICIES):
        diff=loss[i]-loss[0]
        f=s[i,:,:,1]
        calls=s[i,:,:,0].astype(bool)
        result[arm]['ordinary']=dict(bits=float(loss[i].mean()),correct=int((f==actual).sum()),
            calls=int(calls.sum()),work=int(b['work'][calls].sum()),tail=int((diff>2).sum()),
            harm=int(((s[0,:,:,1]==actual)&(f!=actual)).sum()),
            absent_calls=int(calls[b['absent']].sum()),absent_flips=int(((s[0,:,:,1]!=f)&b['absent']).sum()),
            overall=interval(diff,np.ones_like(names)),names=interval(diff,names),other=interval(diff,~names),
            absent=interval(diff,b['absent']))
        keep=all(10*result[arm][c][measure]>=9*result[ref][c][measure]
                 for c,ref in [('Lead','Age4'),('Gap','Always')] for measure in ['kept','kept_both'])
        o=result[arm]['ordinary']
        result[arm]['decision']=verdict(keep,calls.mean(),o['overall'],o['names'])
    expected=(loss[2]-loss[0])*s[3,:,:,0].mean(1,keepdims=True)
    return dict(policies=result,decision=result['Trigger']['decision'],missing=int(b['absent'].sum()),
                random_expectation=float(expected.mean()),random_names=float(expected[names].mean()))
