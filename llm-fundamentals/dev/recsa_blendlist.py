"""F555. Frozen Shared forecasts from one selection of sixteen and two actual reads."""
from pathlib import Path
import sys

import torch

import recsa_streamrank as old
import recsa_blendlist_data as data
import recsa_blendlist_stats as stats
from recsa_blendlist_index import NEW,FIXED,eq
from recsa_streamrank_data import frozen
from recsa_utility_data import archive
from subword_common import digest,load,write


def measure(verify,out,cfg,paths,models,panel,packet,order,ranker):
    raw,work = data.proposals(paths,models,packet,order,ranker)
    assert work['banks']==cfg['indexes']
    hashes = dict(search=old.protected(out/'search.npz',raw,verify))
    views = data.collect(raw,paths,packet,order,panel)
    base = archive(paths[549],'Even-Shared')
    eq(base['read'][:,0],panel['recent'])
    costs = {k:archive(paths[553],k,'Found_Shared_cost')['Found_Shared_cost'] for k in FIXED}
    for k in NEW:
        trace = old.run(models,'Shared',views[k])
        eq(trace.pop('reference'),base['reference'])
        eq(trace['read'][:,0],base['read'][:,0])
        trace['read'] = trace['read'][:,1:]
        costs[k] = trace['cost']
        hashes[k] = old.protected(out/(k+'.npz'),trace,verify)
        print('Replayed Shared on',k,flush=True)
    metrics = stats.measure(panel,views,costs)
    ref = load(paths[553]/'verified.json')['metrics']
    references = {k:ref[k]['Shared']['rows'] for k in FIXED}
    for k in FIXED:
        expected = {**references[k]['Found'],**ref[k]['address']['counts']['Found']}
        assert expected==metrics['rows'][k]
    print('Decisions',*[metrics[k] for k in ('covered','two','reader','decision')],flush=True)
    return dict(raw=hashes,work=work,metrics=metrics,reference=references,decision=metrics['decision'])


@torch.no_grad()
def main(mode,out,root):
    assert mode in ('preflight','run','verify')
    cfg,paths,models,count,panels,pilot,packet,order,ranker = data.bind(root)
    out.mkdir(parents=True,exist_ok=True)
    path = out/'setup.json'
    if mode=='preflight':
        data.preflight(root,cfg,paths,models,panels,pilot,packet,order,ranker)
        assert cfg['frozen']==frozen(models,count,ranker[0])
        write(path,cfg)
        print('F548, F549, F553, positive and damaged controls passed',flush=True)
        return
    setup = load(path)
    assert all(setup[k]==v for k,v in cfg.items())
    assert all(v['value']==0 for v in setup['observations'])
    verify = mode=='verify'
    result = measure(verify,out,setup,paths,models,panels['Even'],packet,order,ranker)
    assert cfg['frozen']==frozen(models,count,ranker[0])
    result['setup'] = digest(path)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
