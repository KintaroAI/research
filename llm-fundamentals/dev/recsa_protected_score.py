"""F558. Limit the entry price of trying a memory on intact text."""
import numpy as np
from recsa_nested_mix import mix
from recsa_reconnect_data import plan
from recsa_contstory import DURATIONS

TARGETS=dict(gain=.020,adjacent=.010,far=.010,specific=.010,intact=-.005,
             removed=-.005,intact512=-.005,removed512=-.005)


def rules(f):
    def m(a,b,p=.5,h=32):
        return mix(a,b,p,h)[0]
    a,b,c=f['Local96'],f['Local32'],f['Local512']
    short=m(a,b)
    local=m(c,short,.25,128)
    read=m(a,f['Tree'])
    old=m(c,a,.25,128)
    out=dict(Short=short,Local=local,Read=read,OldShort=m(old,short,.25,128),
             OldNested=m(old,read,.25,128))
    for k,y in [('Protected',read),('Shifted',m(a,f['Far'])),('Near',m(a,f['Adjacent'])),
                ('Carry',m(a,f['Tree'],.50,128))]:
        out[k]=m(local,y,.125,128)
    assert (out['Protected']-c).sum(1).max()<=-np.log2(.875*.75)+1.e-9
    return out


def verdict(ci,targets=TARGETS):
    if any(ci[k][0]<v for k,v in targets.items()):
        return 'negative'
    if any(ci[k][1]<=0 if v>0 else ci[k][1]<v for k,v in targets.items()):
        return 'inconclusive'
    return 'success'


def stats(panel,results,width):
    price={}
    summary={}
    for tag,f in results.items():
        names=list(plan(f['address']))+(['Supplied'] if tag=='Interrupted' else [])
        row=rules(f)|{k:f[k] for k in names}
        price[tag]={k:v.mean(1) for k,v in row.items()}
        extra=row['Protected']-row['Local']
        summary[tag]=dict(cost={k:float(x.mean()) for k,x in row.items()},
                          worst=float(extra.sum(1).max()),peak=float(extra.max()),
                          harmed=int((extra.sum(1)>0).sum()),work=int(f['work'].sum()))
    a,b,c=(price[k] for k in ('Interrupted','Removed','Intact'))
    def gain(x,k='Local'):
        return x[k]-x['Protected']
    dif=dict(gain=gain(a),far=gain(a,'Shifted'),adjacent=gain(a,'Near'),
             specific=gain(a)-gain(b),removed=gain(b),intact=gain(c),
             intact512=gain(c,'Local512'),removed512=gain(b,'Local512'),
             refresh=gain(a,'Carry'),original=gain(a,'OldShort'))
    rng=np.random.default_rng(5581)
    draws=rng.integers(2048,size=(5000,2048),dtype='i4')
    ci={k:[float(x.mean()),*np.percentile(x[draws].mean(1),[2.5,97.5]).tolist()]
        for k,x in dif.items()}
    first=plan(results['Interrupted']['address'])['Tree'][0][0]
    left,right=panel['source'][128:].T
    overlap=np.maximum(0,np.minimum(first+128,right[:,None])-np.maximum(first,left[:,None]))
    gaps={}
    for w in DURATIONS:
        mask=width==w
        assert mask.sum()==512
        gaps[str(w)]=dict(gain=float(gain(a)[mask].mean()),
                          touched=int((overlap[mask]>0).sum()),
                          stories=int((overlap[mask]>0).any(1).sum()))
    return dict(summary=summary,ci=ci,decision=verdict(ci),refresh=verdict(ci,dict(refresh=.005)),
                gaps=gaps,inputs=4*(543+127+63+191),forecasts=512)
