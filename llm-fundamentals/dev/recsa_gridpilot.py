"""F552. Verify support and literal reader calls before comparing new banks."""
import numpy as np
import torch

import recsa_contcheck as source
import recsa_contindex as previous
import recsa_contpilot as pilot
import recsa_gridindex as index
import recsa_gridread as read
import recsa_protect as protect
from recsa_contstory import N,BANK,Q,COUNT,GROUPS,EQ

METHODS = ('Age4',*index.ARMS)


def literal_views(x,count,lex,arm,record):
    m = 1024 if arm=='Fixed' else count
    pos = np.floor(24+(np.arange(m)+.5)*15696/m).astype(int)
    EQ(record[0],pos)
    assert np.all(pos[1:]-pos[:-1]>=8)
    key = np.stack([np.r_[x[i-24:i],x[i+1:i+25]] for i in pos])
    q = np.stack([x[j-31:j+1] for j in Q])
    if arm=='Grid':
        key = np.where(lex['labels'][key],10000,key)
        q = np.where(lex['labels'][q],10000,q)
    EQ(key,record[1])
    EQ(q,record[2])
    assert pos[-1]+24<BANK


def test_bank(locator,x,lex,earlier):
    prior = previous.lookup(locator,lex,x)
    EQ(prior['at'][0],earlier)
    n = prior['count']
    proposed,prices = [],[]
    later = x.copy()
    limits = (0,31,63,96)
    for i,j in enumerate(limits):
        later[i,Q[j]+1:] = (later[i,Q[j]+1:]+1543)%10000
    for arm in index.ARMS:
        views = index.inputs(x,arm,n,lex)
        for i,line in enumerate(views):
            literal_views(x[i],n[i],lex,arm,line)
            if arm=='Fixed':
                for actual,expected in zip(line,index.views(x[i],'Fixed'),strict=True):
                    EQ(actual,expected)
        record,_ = index.lookup(locator,views,True)
        changed,_ = index.lookup(locator,index.inputs(later,arm,n,lex))
        EQ(changed['key_hash'],record['key_hash'])
        for i,j in enumerate(limits):
            for key in ('at','work','cos'):
                EQ(changed[key][i,:j+1],record[key][i,:j+1])
        proposed.append(record['at'])
        prices.append(record['work'])
    return np.stack(proposed,1),np.stack(prices,1),later,limits


def verify_floor(pred,values,guarded):
    z = pilot.cpu(pred[0])
    a = protect.probability(z[0])
    for arm in range(1,4):
        r = protect.probability(z[arm])
        scale = protect.factors(a,r,[.05])[.05]['Floor']
        p = protect.apply(a,r,'Floor',.05,scale)
        np.testing.assert_allclose(values['scale'][0,arm-1].cpu().numpy(),scale,rtol=0,atol=protect.TOL)
        np.testing.assert_allclose(guarded[0,arm-1].cpu().numpy(),p,rtol=0,atol=protect.TOL)
        EQ(values['top'][0,arm+3].cpu().numpy(),p.argmax(1))


def reader_calls(reader,x,at,changed,limits):
    z = read.forecasts(reader,pilot.gpu(x[:,:N]),pilot.gpu(at))
    probe = read.forecasts(reader,pilot.gpu(changed[:,:N]),pilot.gpu(at))
    for i,j in enumerate(limits):
        assert torch.equal(z[i,:,:j+1],probe[i,:,:j+1])
    values,guarded = read.forecast(z)
    verify_floor(z,values,guarded)
    y = x[:,-COUNT:]
    old = dict(raw=pilot.cpu(z[:,0].gather(-1,pilot.gpu(y[:,:,None]))),
               loss=-np.log2(protect.probability(pilot.cpu(z[:,0]).reshape(-1,10000))
                      [np.arange(y.size),y.ravel()]).reshape(4,1,COUNT))
    old['raw'] = old['raw'].transpose(0,2,1)
    old.update({k:v[:,:1].cpu().numpy() for k,v in values.items() if k in ('normal','top','peak')})
    packed = read.pack(z,pilot.gpu(y),values,old)
    cost = read.costs(packed,old)
    realized = -guarded.gather(-1,pilot.gpu(y)[:,None,:,None].expand(-1,3,-1,-1))[...,0].log2()
    np.testing.assert_allclose(cost[:,3:],realized.cpu().numpy(),rtol=0,atol=protect.TOL)
    rows = np.repeat(x[:1],COUNT,axis=0)
    detail = {}
    for j,method in enumerate(METHODS):
        centers = at[0,j-1].astype('i8') if j else None
        addr = pilot.address(Q,centers)
        truth = pilot.literal(reader,rows,Q,addr)
        detail[method] = pilot.compare(pilot.cpu(z[0,j]),truth,y[0])
    return detail,packed


@torch.no_grad()
def qualify(out,root,reader,locator,panel,lex,word):
    support = source.check(out,root,panel,lex)
    counts = word['Interrupted']['count']
    reach = {name:index.coverage(panel,lex,counts,name) for name in ('Word',*index.ARMS)}
    assert reach['Word']['eligible']==support['events']==3702 and support['stories']==1371
    print('available aligned groups',reach,flush=True)
    pilot.previous(root,reader,locator)
    benefits,controls = pilot.oracle(reader,panel,lex)
    assert benefits==source.load(out/'setup.json')['oracle']
    checks = {}
    reference = np.load(out/'pilot.npz')
    for name in GROUPS:
        x = panel[name][:4]
        at,work,changed,limits = test_bank(locator,x,lex,reference[name+'_at'])
        checks[name],fields = reader_calls(reader,x,at,changed,limits)
        controls.update({name+'_'+k:v for k,v in dict(fields,at=at,work=work).items()})
        print('literal calls',name,checks[name],flush=True)
    return dict(oracle=benefits,drift=checks,support=support,coverage=reach),controls
