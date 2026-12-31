"""F555. CPU verification from immutable historical archives and new trace arrays."""
from pathlib import Path
import sys

import numpy as np
import torch

import audit546
import audit549
import audit555_search as search
import audit555_stats as stats
import recsa_repeatread_data as previous
from audit257 import digest,load
from audit524 import archive,close,replay
from audit553 import state

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00543-recsa-blendlist.json'
eq = np.testing.assert_array_equal


def validate(out,root):
    r,cfg = load(out/'verified.json'),load(out/'setup.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    assert cfg['spec_sha256']==digest(SPEC) and load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for k,v in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==v
    _,paths,_ = previous.bind(root)
    for n,tag in [(548,'admitted'),(549,'repeatread'),(553,'streamrank')]:
        path = paths[n] = root/f'exp_{n:05d}'/('001_'+tag)
        assert digest(path/'verified.json')==cfg['archives'][str(n)]
    assert r['work']['banks']==cfg['indexes']
    return paths,r


def labels(paths,base,out,record):
    src = paths[542]
    original = load(src/'verified.json')
    rows = load(src/'rows.json')['active']
    order = np.lexsort(([d['index'] for d in rows],[d['shard'] for d in rows]))
    corpus = dict(np.load(src/'sources.npz'))
    words = np.vstack((corpus['active'][:,:128],corpus['fill']))
    q = corpus['active'][order,224:320]
    eq(q,base['query'][:3072])
    writer = torch.load(paths[370]/'Random-4096.pt',map_location='cpu',weights_only=True)
    net = state(paths[548]/'FoundCombine-3072.pt')
    normalization = np.load(paths[548]/'fit.npz')
    prior = archive(paths[553],load(paths[553]/'verified.json'),'selection')
    raw = archive(out,record,'search')
    sides,parts = [],{k:[] for k in stats.METHODS}
    for b,bank in enumerate(corpus['bank']):
        x = words[bank]
        route = archive(src,original,f'b{b}-routes')
        prefix = str(b)+'_'
        z = {k[len(prefix):]:v for k,v in raw.items() if k.startswith(prefix)}
        z['full'] = route['work']
        z.update({k:z[k+'_ids'] for k in stats.METHODS})
        space = record['work']['banks'][b]
        search.tree(route,z,space)
        search.lexical(x,q,writer['letters'].numpy(),z,space)
        search.chosen(z,route,prior,q,x,b,writer,normalization,net)
        sides.append(z)
        for k in stats.METHODS:
            chosen = z[k+'_choice']
            cos = np.sum(search.unit(route['v'])[:,None]*search.unit(route['key'][chosen]),2)
            hit = bank[chosen]==order[:,None]
            valid = (bank[z[k]]==order[:,None]).any(1)
            parts[k].append(dict(all=valid,hit=hit,cosine=cos,ids=z[k]))
        print('CPU beam, postings, finalists and work passed on bank',b,flush=True)
    search.work(record['work'],sides)
    return {k:{f:np.concatenate([row[f] for row in parts[k]]) for f in parts[k][0]} for k in parts}


def main(out,root):
    torch.set_num_threads(1)
    paths,record = validate(out,root)
    prior = audit549.params(paths)[0]
    base = audit549.inputs(paths,'Even')
    rows = labels(paths,base,out,record)
    ref = load(paths[553]/'verified.json')
    known = archive(paths[549],load(paths[549]/'verified.json'),'Even-Shared')
    prices = {}
    for k in stats.METHODS:
        if k in ('Even','RareKeys'):
            prices[k] = archive(paths[553],ref,k)['Found_Shared_cost']
            assert record['reference'][k]==ref['metrics'][k]['Shared']['rows']
        else:
            z = archive(out,record,k)
            z['reference'] = known['reference']
            costs = np.concatenate((base['recent'][:,None],z['read']),1)
            w = audit546.prior(z,rows[k],'Shared',prior)
            prices[k] = z['cost']
            close(replay(w,costs),prices[k])
    stats.evaluate(rows,prices,base,record['metrics'])
    assert record['decision']==record['metrics']['decision']
    print('CPU Shared forecasts, effects, bootstrap and decisions passed')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
