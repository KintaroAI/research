"""F553 CPU ranking and matched continuation checks, independent of the new scorer."""
from pathlib import Path
import sys
import numpy as np
import torch

import audit544
import audit545
import audit546
import audit549
import audit553_stats as stats
import recsa_repeatread_data as joined
from audit257 import digest,load
from audit524 import close,replay,archive

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00541-recsa-streamrank.json'
eq = np.testing.assert_array_equal
MODES = ('Original','Exact','Found')


def state(path):
    return {k:v.numpy().astype(float) for k,v in
            torch.load(path,map_location='cpu',weights_only=True).items()}


def candidates(paths,raw,selector,base):
    p = paths[542]
    rows = load(p/'rows.json')['active']
    order = np.lexsort(([d['index'] for d in rows],[d['shard'] for d in rows]))
    corpus = dict(np.load(p/'sources.npz'))
    words = np.vstack((corpus['active'][:,:128],corpus['fill']))
    known = paths[548]
    fit = np.load(known/'fit.npz')
    net = state(known/'FoundCombine-3072.pt')
    weights = torch.load(paths[370]/'Random-4096.pt',map_location='cpu',weights_only=True)
    labels = weights['letters'].numpy()
    rarity = weights['prior'].double().numpy()
    packets = {m:[] for m in MODES}
    for b,bank in enumerate(corpus['bank']):
        q = corpus['active'][order,224:320]
        records = words[bank]
        z = archive(p,load(p/'verified.json'),f'b{b}-routes')
        pr = f'{selector}_{b}_'
        ids = raw[pr+'ids']
        k,v = z['key'],z['v']
        if selector=='Even':
            seen = z['visited']
            assert seen.shape==(3072,192)
            for g in np.arange(3072).reshape(-1,64):
                visits = seen[g]
                price = (k[visits]*audit545.unit(v[g])[:,None]).sum(2)
                eq(ids[g],np.take_along_axis(visits,np.lexsort((visits,-price))[:,:16],1))
            basepair = ids[:,:2]
        else:
            eq(ids,z['pool'])
            rest = ids[:,1:]
            price = (k[rest]*audit545.unit(v)[:,None]).sum(2)
            best = np.lexsort((rest,-price))[:,0]
            basepair = np.c_[ids[:,0],rest[np.arange(len(rest)),best]]
        eq(basepair,z[selector])
        eq(raw[pr+'Original'],basepair)
        used = np.union1d(raw[f'Even_{b}_ids'],raw[f'RareKeys_{b}_ids'])
        cut = np.searchsorted(used,ids)
        eq(used[cut],ids)
        x,y = raw[f'{b}_halves'].transpose(1,0,2)
        eq((audit545.unit(x)+audit545.unit(y)).astype('f2'),k[used])
        a = raw[pr+'features']
        audit545.features(a,records[used],q,cut,(k[used],x,y,v),rarity,labels)
        price = audit545.logits((a-fit['Found_mean'])/fit['Found_sd'],net)
        close(price,raw[pr+'score'])
        actual = (audit545.unit(k[used])[cut]*audit545.unit(v)[:,None]).sum(2)
        close(actual,raw[pr+'cos'])
        for name,score in [('Found',price),('Exact',actual)]:
            eq(raw[pr+name],np.take_along_axis(ids,np.argsort(-score,kind='stable')[:,:2],1))
        for m in MODES:
            pair = raw[pr+m]
            cos = (audit545.unit(k[pair])*audit545.unit(v)[:,None]).sum(2)
            packets[m].append(dict(cosine=cos,records=records[pair],present=np.isin(order,bank),
                                   hit=bank[pair]==order[:,None],covered=(bank[ids]==order[:,None]).any(1)))
    a = {m:{k:np.r_[packets[m][0][k],packets[m][1][k]] for k in packets[m][0]} for m in MODES}
    eq(a['Original']['records'],base['records'])
    close(a['Original']['cosine'],base['cosine'])
    return a


def pointer(base,row,z,cache,emb,net):
    recent = np.exp2(-base['recent'])
    close(z['cost'],-np.log2((1-z['gate'])*recent+z['gate']*z['copy']))
    for start in range(0,6144,64):
        s = slice(start,start+64)
        t = slice(start%3072,start%3072+64)
        y = base['target'][s]
        last = np.c_[base['query'][s,-1],y[:,:-1]]
        x = row['records'][s]
        gate,weights = audit544.head(net,emb,cache['hidden'][t],cache['entropy'][t],last,x,row['cosine'][s])
        close(weights.sum(2),1.)
        match = x.reshape(64,1,256)==y[:,:,None]
        eq(z['copy'][s]>0,match.any(2))
        copy = np.sum(weights*match,axis=2)
        cost = -np.log2((1-gate)*recent[s]+gate*copy)
        np.testing.assert_allclose(gate,z['gate'][s],rtol=2.e-5,atol=5.e-6)
        np.testing.assert_allclose(copy,z['copy'][s],rtol=2.e-5,atol=5.e-6)
        np.testing.assert_allclose(cost,z['cost'][s],rtol=0,atol=6.e-5)


def main(out,root):
    torch.set_num_threads(1)
    r,cfg = load(out/'verified.json'),load(out/'setup.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    assert cfg['spec_sha256']==digest(SPEC) and load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for k,v in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==v
    _,paths,_ = joined.bind(root)
    for n,tag in ((548,'admitted'),(549,'repeatread')):
        p = paths[n] = root/f'exp_{n:05d}/001_{tag}'
        assert digest(p/'verified.json')==cfg['archives'][str(n)]
    ref = load(paths[549]/'verified.json')
    prior,table,models = audit549.params(paths)
    cache = archive(paths[549],ref,'audit')
    inputs = archive(out,r,'selection')
    for name in ('Even','RareKeys'):
        base = audit549.inputs(paths,name)
        views = candidates(paths,inputs,name,base)
        raw = archive(out,r,name)
        i = np.arange(3072)
        index = [i+(base['present'][:3072]!=x)*3072 for x in (True,False)]
        hits = {m:row['hit'][index[0]] for m,row in views.items()}
        assert all(not row['covered'][index[1]].any() for row in views.values())
        result = r['metrics'][name]
        hit = stats.support(hits,views['Found']['covered'][index[0]],ref['results'][name],result)
        for reader in ('Shared','Pointer'):
            old = archive(paths[549],ref,name+'-'+reader)
            cost = dict(Original=old['cost'])
            for m in ('Exact','Found'):
                prefix = m+'_'+reader+'_'
                z = {k[len(prefix):]:v for k,v in raw.items() if k.startswith(prefix)}
                cost[m] = z['cost']
                if reader=='Shared':
                    z['reference'] = old['reference']
                    v = np.concatenate((base['recent'][:,None],z['read']),axis=1)
                    w = audit546.prior(z,views[m],reader,prior)
                    close(replay(w,v),z['cost'])
                else:
                    pointer(base,views[m],z,cache,table,models['Pointer'])
            stats.scoring(name,result[reader],cost,base['recent'],hit,index)
        print('CPU finalist, forecast, copy and stream checks passed',name,flush=True)
    stats.work(r)
    assert r['decision']==r['metrics']['Even']['Shared']['decision']


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
