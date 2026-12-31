"""F564. Paired losses of the identical endings under a different clock."""
import numpy as np

NAMES=('Local512','Local','Always','History','Equal')
PRIMARY=dict(retain=0.,specific=0.,intact=-.005,removed=-.005,full_intact=-.005,full_removed=-.005)
GATE=dict(skips=.4,margin=0.)


def decide(ci,thresholds):
    if any(ci[k][0]<v for k,v in thresholds.items()):
        return 'negative'
    return 'inconclusive' if any(ci[k][1]<v for k,v in thresholds.items()) else 'success'


def crop(x,at,n=128):
    return x.reshape(len(at),-1)[np.arange(len(at))[:,None],at[:,None]+np.arange(n)]


def measures(raw,ref,end,left,source):
    table={}
    price={}
    for tag,r in raw.items():
        zones=dict(whole=(end*0,512),ending=(end-128,128),resume=(end-left,32))
        table[tag]={}
        cost=price[tag]={}
        for zone,(start,size) in zones.items():
            section=cost[zone]={}
            for k in NAMES:
                v=r[k]
                section[k]=crop(v,start,size).mean(1)
                if k in ('Always','History','Equal'):
                    calls=r[k+'_calls'].repeat(32,axis=1)
                    section[k+'Share']=crop(calls,start,size).mean(1)
            table[tag][zone]={k:float(x.mean()) for k,x in section.items()}
        cost['aligned']={k:ref[tag][k].mean(1) for k in NAMES}
        a=cost['ending']
        table[tag]['phase']=[float((a['Local']-a['History'])[end//32==j].mean()) for j in range(12,16)]
        table[tag]['work']=int(r['work'].sum())
        table[tag]['harmed']=int((a['History']-a['Local']>1.e-10).sum())
        for k in NAMES[2:]:
            assert (r[k]-r['Local512']).mean(1).max()<.005
    x,y,z=[price[k] for k in ('Interrupted','Removed','Intact')]
    def margin(t):
        return (t['ending']['Local']-t['ending']['History']
                -.6*(t['aligned']['Local']-t['aligned']['History']))
    def guard(t,k='ending'):
        return t[k]['Local512']-t[k]['History']
    def gain(key):
        return x['ending']['Local']-x['ending'][key]
    effects=dict(retain=margin(x),specific=margin(x)-margin(y),intact=guard(z),removed=guard(y),
                 full_intact=guard(z,'whole'),full_removed=guard(y,'whole'),
                 skips=1-z['ending']['HistoryShare'],margin=gain('History')-.8*gain('Always'),
                 gain=gain('History'),always=gain('Always'),extra=gain('History')-gain('Always'),
                 contrast=gain('History')-(y['ending']['Local']-y['ending']['History']))
    idx=np.random.default_rng(5642).integers(2048,size=(5000,2048),dtype='i4')
    ci={k:[float(v.mean()),*np.percentile(v[idx].mean(1),[2.5,97.5]).tolist()]
        for k,v in effects.items()}
    r=raw['Interrupted']
    s=np.clip(r['address']//8*8-60,0,15616)
    overlap=(s<source[:,1,None])&(s+128>source[:,0,None])
    lag=np.arange(0,512,32)[None,:]-(end-left)[:,None]
    contact={}
    for key in ('Always','History','Equal'):
        hit=overlap&r[key+'_calls'].reshape(-1,16)&(lag>=0)&(lag<left[:,None])
        first=np.where(hit,lag,1000).min(1)
        contact[key]=dict(stories=int((first<1000).sum()),median=float(np.median(first[first<1000])),
                          within64=int((first<=64).sum()))
    return dict(ci=ci,decision=decide(ci,PRIMARY),gate=decide(ci,GATE),table=table,contact=contact)
