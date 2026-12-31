"""F561. Validate the two cohorts, unique reads and paired population effects."""
from pathlib import Path
import sys

import numpy as np
import torch

import audit546
import audit549
import audit561_search as check
import audit561_stats as stats
from audit553 import state
from audit257 import load,digest
from audit524 import close,replay,archive
from recsa_repeatread_data import bind
from recsa_doublebank_data import SPEC,PINS

eq = np.testing.assert_array_equal


def validate(root,out):
    cfg,r = load(out/'setup.json'),load(out/'verified.json')
    assert cfg['spec_sha256']==digest(SPEC) and load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    assert r['setup']==digest(out/'setup.json') and r==load(out/'scores.json')
    for k,v in cfg['code'].items():
        assert digest(SPEC.parent.parent/'dev'/(k+'.py'))==v
    _,paths,_ = bind(root)
    for n,(tag,pin) in PINS.items():
        x = paths[n] = root/f'exp_{n:05d}'/('001_'+tag)
        assert pin==digest(x/'verified.json')==cfg['archives'][str(n)]
    paths[548] = root/'exp_00548/001_admitted'
    assert cfg['archives']['548']==digest(paths[548]/'verified.json')
    assert r['work']['index']==cfg['growth']
    return paths,r


def assemble(paths,b):
    records,sources,truth,keys,queries = [],[],[],[],[]
    for block,n in enumerate((478,542)):
        path = paths[n]
        rows = load(path/'rows.json')['active']
        order = np.array(sorted(range(len(rows)),key=lambda i:(rows[i]['shard'],rows[i]['index'])))
        z = dict(np.load(path/'sources.npz'))
        ids = {k:i+49152*block for i,k in enumerate(z['bank'][b])}
        x = np.r_[z['active'][:,:128],z['fill']]
        records.append(x[z['bank'][b]])
        sources.append(z['active'][order])
        truth.append([ids.get(i,-1) for i in order])
        data = archive(path,load(path/'verified.json'),f'b{b}-'+('keys' if n==478 else 'routes'))
        keys.append(data['key'])
        queries.append(data['v'][np.argsort(z['ask'][b])[order]] if n==478 else data['v'])
    x,y,t = np.vstack(records),np.vstack(sources),np.concatenate(truth)
    eq(x[t[t>=0]],y[t>=0,:128])
    return x,y[:,224:320],t,np.vstack(keys),np.vstack(queries)


def prices(z,raw,anchor,k,v,params):
    pool = np.hstack([z[m+'_choice'] for m in check.NAMES])
    asked = np.unique(pool+98304*np.arange(6144)[:,None])
    eq(raw['cached'],asked)
    price = {}
    for m in check.NAMES:
        ids = z[m+'_choice']
        lookup = np.searchsorted(asked,ids+98304*np.arange(6144)[:,None])
        eq(raw[m+'_views'],lookup)
        cos = np.sum(check.unit(k[ids])*check.unit(v)[:,None],2)
        packet = dict(w=raw[m+'_w'],reference=anchor['reference'],observed=raw['visible'][lookup])
        cfg = audit546.prior(packet,dict(cosine=cos),'Shared',params)
        future = np.concatenate((anchor['recent'][:,None],raw['prices'][lookup]),1)
        price[m] = raw[m+'_cost']
        close(replay(cfg,future),price[m])
    return price,len(asked)


def work(w,views,charges):
    assert w['views']==sum(views) and w['padded']==sum((v+31)//32*32 for v in views)
    assert w['possible']==245760 and w['trials']==12288 and w['records']==98304
    assert w['half']==[642,87] and w['full']==[1278,192] and w['Shared']==[637,352]
    assert w['stored_text']==w['folded']==w['halves']//2==98304*256
    assert w['comparison_records']==16 and w['selected']==2 and w['tree_order']==98304*4
    assert w['tree_nodes']==65535*256 and w['offline_record_scans']==sum(v['offline'].sum() for v in charges)
    for label,t in w['lex'].items():
        counts = np.vstack([b[label+'_work'] for b in charges])
        for key,row in zip('terms clues visits reached fallback events matched reads'.split(),
                           [*counts.T,counts[:,3]+counts[:,4]],strict=True):
            assert t[key]==dict(total=int(row.sum()),maximum=int(row.max()))


def main(out,root):
    torch.set_num_threads(1)
    paths,r = validate(root,out)
    anchor = archive(out,r,'common')
    params = audit549.params(paths)[0]
    cfg = torch.load(paths[370]/'Random-4096.pt',map_location='cpu',weights_only=True)
    letters = cfg['letters'].numpy()
    prior = cfg['prior'].double().numpy()
    model = state(paths[548]/'FoundCombine-3072.pt')
    norm = np.load(paths[548]/'fit.npz')
    covered,choice,cost,read,charges = [],[],[],[],[]
    for b in (0,1):
        x,q,t,k,v = assemble(paths,b)
        eq(v,anchor['queries'])
        z = archive(out,r,'search'+str(b))
        check.branches(paths,k,v,b,z)
        covered.append(check.capped(x,q,z,b,letters,r['work']['index'][b],t))
        print('Verified source reach and lists',b,flush=True)
        choice.append(check.final(z,x,q,k,v,norm,model,prior,letters,t))
        raw = archive(out,r,'read'+str(b))
        price,n = prices(z,raw,anchor,k,v,params)
        cost.append(price)
        read.append(n)
        charges.append({k:y for k,y in z.items() if k=='offline' or k.endswith('_work')})
        print('Verified choices, forecasts and accounting',b,flush=True)
    eq(choice[0]['Mix']['present'],~choice[1]['Mix']['present'])
    access = {k:covered[0][k]|covered[1][k] for k in covered[0]}
    trial = {k:np.stack([bank[k] for bank in cost]) for k in cost[0]}
    ref = archive(paths[555],load(paths[555]/'verified.json'),'Mix')['cost'].reshape(2,3072,32)
    stats.evaluate(r,choice,trial,access,anchor['recent'],ref)
    work(r['work'],read,charges)
    print('Verified cohort uncertainty, arrival bias, reservoir and decisions')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
