"""F566. CPU audit of every allocation, shortlist, pair, read and comparison."""
from pathlib import Path
import sys
import numpy as np
import torch

import audit546
import audit549
import audit561
import audit566_search as check
import audit566_stats as stats
from audit553 import state
from audit257 import digest,load
from audit524 import archive,close,replay
from recsa_repeatread_data import bind

SPEC = Path(__file__).resolve().parents[1]/'tasks/00554-recsa-spread.json'
eq = np.testing.assert_array_equal


def validated(root,out):
    cfg,r = load(out/'setup.json'),load(out/'verified.json')
    assert cfg['spec_sha256']==digest(SPEC) and load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    assert r['setup']==digest(out/'setup.json') and r==load(out/'scores.json')
    for k,h in cfg['code'].items():
        assert digest(SPEC.parent.parent/'dev'/(k+'.py'))==h
    _,paths,_ = bind(root)
    for k,tag in ((548,'admitted'),(561,'doublebank')):
        paths[k] = root/f'exp_{k:05d}'/('001_'+tag)
        assert digest(paths[k]/'verified.json')==cfg['archives'][str(k)]
    old = load(paths[561]/'verified.json')
    assert old['work']['index']==r['work']['index']
    return paths,r,old


def prices(z,raw,common,key,v,params,prev):
    ranking = np.hstack([z[name+'_choice'] for name in check.RUN])
    lookup = np.unique(ranking+98304*np.arange(6144)[:,None])
    eq(raw['rows'],lookup)
    values = {k:prev[k+'_cost'] for k in check.OLD}
    for k in check.RUN:
        ids = z[k+'_choice']
        ix = np.searchsorted(lookup,ids+98304*np.arange(6144)[:,None])
        cos = np.sum(check.unit(key[ids])*check.unit(v)[:,None],2)
        data = dict(w=raw[k+'_w'],reference=common['reference'],observed=raw['cache'][ix,:96])
        p = audit546.prior(data,dict(cosine=cos),'Shared',params)
        cost = np.concatenate((common['recent'][:,None],raw['cache'][ix,96:]),1)
        values[k] = raw[k+'_cost']
        close(values[k],replay(p,cost))
    return values,len(lookup)


def main(out,root):
    torch.set_num_threads(1)
    paths,r,old = validated(root,out)
    params = audit549.params(paths)[0]
    common = archive(paths[561],old,'common')
    writer = torch.load(paths[370]/'Random-4096.pt',map_location='cpu',weights_only=True)
    letters,prior = writer['letters'].numpy(),writer['prior'].double().numpy()
    net = state(paths[548]/'FoundCombine-3072.pt')
    fit = np.load(paths[548]/'fit.npz')
    cover,choice,cost,read,charges = [],[],[],[],[]
    for b in (0,1):
        x,q,t,key,v = audit561.assemble(paths,b)
        eq(v,common['queries'])
        z = archive(out,r,'search'+str(b))
        base = archive(paths[561],old,'search'+str(b))
        a = check.access(x,q,z,b,letters,t,base)
        cover.append(a)
        print('Verified lists and allocation',b,flush=True)
        choice.append(check.choices(z,base,x,q,key,v,fit,net,prior,letters,t))
        raw = archive(out,r,'read'+str(b))
        prev = archive(paths[561],old,'read'+str(b))
        vals,n = prices(z,raw,common,key,v,params,prev)
        cost.append(vals)
        read.append(n)
        tags = {k:v for k,v in z.items() if k.endswith(('_work','_extra')) or k=='offline'}
        tags.update(Mix_work=base['Lex_work'],Sample_work=base['Sample_work'])
        charges.append(tags)
        print('Verified finalists and reads',b,flush=True)
        del z,raw,prev,base
    known = {k:np.stack([z[k] for z in cover]) for k in cover[0]}
    for k,f in {'Mix':'Lex','Sample':'Sample'}.items():
        counts = old['metrics']['pooled']['access']
        assert known[k].sum((0,2)).tolist()==[counts['Before'],counts[f]]
    trial = {k:np.stack([z[k] for z in cost]) for k in cost[0]}
    stats.cost(r['work'],charges,read)
    stats.evaluate(r['metrics'],r['work'],choice,trial,known,common['recent'])
    assert r['metrics']['decision']==r['decision']
    print('Verified costs, uncertainty and outcomes')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
