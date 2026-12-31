"""F561. Frozen retrieval and prediction with an appended bank and capped postings."""
from pathlib import Path
import sys

import numpy as np
import torch

import recsa_doublebank_data as data
import recsa_doublebank_read as reader
import recsa_doublebank_search as search
import recsa_doublebank_stats as stats
import recsa_streamrank as earlier
from recsa_utility_data import archive
from recsa_sharedprice import causal
from subword_common import load,write,digest,observations

eq = np.testing.assert_array_equal


def qualifying_prices(paths,models,joined,baseline):
    x,y = joined['query'],joined['target']
    known = archive(paths[555],'search','0_Mix_choice','1_Mix_choice')
    ref = np.load(paths[548]/'outputs.npz')
    for b in range(2):
        keys = data.keys(paths,b)
        v = data.stream.reader.encode(models[1],x)
        positions = baseline['slots'][b]%3072
        fixed = ref[f'Rare_{b}_FoundCombine'][positions,:2]
        later = known[f'{b}_Mix_choice']
        ids = np.vstack((fixed,later+49152))
        keep = np.r_[0:32,3072:3104]
        records = joined['bank'][b][ids[keep]]
        sim = data.stream.reader.cosine(keys[ids[keep]],v[keep])
        inp = (x[keep],y[keep],records,sim)
        out = earlier.readers.run(models,'Shared',*inp,count=True)
        prior = np.vstack((baseline['earlier'][b],baseline['held'][b]))
        np.testing.assert_allclose(out['cost'],prior[keep],atol=2.e-11,rtol=0)
        eq(out['read'][:,0],baseline['recent'][keep])
        causal(models,'Shared',out,*inp)


def qualify(root,cfg,paths,models,panels,pilot,packet,order,ranker,joined,baseline):
    from test_recsa_doublebank import tests
    tests()
    cfg['overlap'] = data.check_overlap(root,paths,joined)
    data.prior.preflight(root,cfg,paths,models,panels,pilot,packet,order,ranker)
    assert cfg['indexes']==load(paths[555]/'setup.json')['indexes']
    qualifying_prices(paths,models,joined,baseline)
    cfg['growth'] = []
    for b,bank in enumerate(joined['bank']):
        key = data.keys(paths,b)
        v = data.stream.reader.encode(models[1],joined['query'])
        order,left,right = data.indexes(paths,b)
        nodes = search.tree(key,left,right)
        groups = []
        for width in (64,29):
            ids,seen = search.beam(order,nodes,v[:32],key,width)
            assert ids.shape==(32,16) and seen.shape==(32,3*width)
            groups.append(ids)
        index = search.Index(bank,models[1].letters.cpu().numpy(),b)
        cfg['growth'].append(index.profile)
        rows = index.search(joined['query'][np.r_[0:16,3072:3088]])
        assert (rows['Lex_work'][:,2]==rows['Reverse_work'][:,2]).all()
        assert (rows['Lex_work'][:,2]==rows['Sample_work'][:,2]).all()
        assert np.any(rows['Sample']!=rows['Reverse'])
        del index
        print('Qualified doubled tree and admission on bank',b,flush=True)
    cfg['observations'] = observations(data.SPEC,dict(archives=(0,len(paths)),separate=(0,6144),
        anchors=(0,128),pilots=(0,256),arrival=(0,2),scoring=(0,10)))


def run(out,verify,setup,paths,models,ranker,samples,reference):
    text,y = samples['query'],samples['target']
    a,b = reader.joint(models[0],text,y)
    eq(b,reference['recent'])
    query = data.stream.reader.encode(models[1],text)
    names = search.NAMES
    banks,raw,hashes,compact = [],dict(reference=a,recent=b),{},{}
    views = padded = 0
    positions,prices,support = [],[],[]
    for j,x in enumerate(samples['bank']):
        letters = models[1].letters.cpu().numpy()
        k = data.keys(paths,j)
        order,left,right = data.indexes(paths,j)
        nodes = search.tree(k,left,right)
        index = search.Index(x,letters,j)
        assert index.profile==setup['growth'][j]
        banks.append(index.profile)
        print('Capped lists built',j,flush=True)
        z = index.search(text)
        del index
        for name,width in [('Even',64),('Tree',29)]:
            z[name],z[name+'_leaves'] = search.beam(order,nodes,query,k,width)
        print('Completed search',j,flush=True)
        selected = reader.finalists(models[1],ranker,x,text,k,query,search.menu(z))
        trace,n,m = reader.forecast(models,text,y,x,k,query,selected,b,a)
        views += n
        padded += m
        support.append(search.coverage(z,samples['truth'][j],x,letters))
        positions.append({name:(selected[name+'_ids'],selected[name+'_choice']) for name in names})
        prices.append({name:trace[name+'_cost'] for name in names})
        for name in ('RareKeys',*search.POLICIES):
            compact[f'{j}_{name}_work'] = z[name+'_work']
        compact[f'{j}_offline'] = z['offline']
        hashes['search'+str(j)] = earlier.protected(out/f'search{j}.npz',dict(**z,**selected),verify)
        hashes['read'+str(j)] = earlier.protected(out/f'read{j}.npz',trace,verify)
        print('Read and recorded',j,n,m,flush=True)
    hashes['common'] = earlier.protected(out/'common.npz',dict(**raw,queries=query),verify)
    choices = {k:[np.stack([x[k][i] for x in positions]) for i in range(2)] for k in names}
    cost = {k:np.stack([x[k] for x in prices]) for k in names}
    access = {k:np.stack([x[k] for x in support]) for k in support[0]}
    metrics = stats.assess(samples['truth'],choices,cost,reference,access)
    work = stats.accounting(banks,compact,views,padded)
    print('Decisions',*[metrics[k]['decision'] for k in stats.SCOPES],metrics['arrival'],flush=True)
    return dict(metrics=metrics,work=work,raw=hashes,decision=metrics['decision'])


@torch.no_grad()
def main(mode,out,root):
    assert mode in ('preflight','run','verify')
    cfg,paths,models,count,panels,pilot,packet,order,ranker = data.bind(root)
    joined = data.join(paths)
    reference = data.reference(paths,joined)
    out.mkdir(parents=True,exist_ok=True)
    target = out/'setup.json'
    if mode=='preflight':
        qualify(root,cfg,paths,models,panels,pilot,packet,order,ranker,joined,reference)
        assert cfg['frozen']==data.stream.frozen(models,count,ranker[0])
        write(target,cfg)
        print('Doubled banks, supplied source, history, damage and reader checks passed')
        return
    checks = load(target)
    assert all(checks[k]==v for k,v in cfg.items())
    assert all(v['value']==0 for v in checks['observations'])
    verify = mode=='verify'
    result = run(out,verify,checks,paths,models,ranker,joined,reference)
    assert cfg['frozen']==data.stream.frozen(models,count,ranker[0])
    result['setup'] = digest(target)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
