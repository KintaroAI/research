"""F571. Sparse unordered pairs on the matched two-cohort F561 interruption panel."""
from pathlib import Path
import sys

import numpy as np
import torch

import recsa_spread as controls
import recsa_doublebank_data as data
import recsa_doublebank_search as original
import recsa_pairclue_search as search
import recsa_pairclue_read as read
import recsa_pairclue_stats as stats
from recsa_streamrank import protected
from recsa_utility_data import archive
from subword_common import HERE,digest,load,write,observations,stream
from tag_index import frequency
from posting_budget import tag

SPEC = HERE.parent/'tasks/00559-recsa-pairclue.json'
F471 = '603450843fe9d1ce1fde00140fb8107af046e489cdd61e8248e26c45aa795c62'
F257 = '3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b'
MODULES = ('recsa_pairclue','recsa_pairclue_search','recsa_pairclue_read','recsa_pairclue_stats',
           'test_recsa_pairclue','audit571','audit571_search','audit571_stats',
           'pairpost_index','posting_budget','tag_index')
eq = np.testing.assert_array_equal


def bind(root):
    # Reuse F566's F561 qualification code. No F566 outcomes enter this comparison.
    cfg,paths,models,count,pilot,ranker,panel = controls.bind(root)
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    src = root/'exp_00471/001_tags'
    data_path = root/'exp_00257/001_corpus'
    for n,h,f in ((471,F471,src),(257,F257,data_path)):
        assert digest(f/'verified.json')==digest(f/'scores.json')==h
        cfg['archives'][str(n)] = h
    assert digest(src/'records.npz')==load(src/'verified.json')['raw']
    assert digest(data_path/'train.bin')==load(data_path/'verified.json')['splits']['train']['sha']
    with np.load(src/'records.npz') as r:
        df = r['df']
        eq(r['letters'],models[1].letters.cpu().numpy())
        eq(df,frequency(stream(data_path,'train')[:65536*64].reshape(-1,64)))
        eq(r['Rare8Tags'],tag(r['source'],df,r['letters']))
    cfg.update(spec_sha256=digest(SPEC),table_bytes=df.nbytes)
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    return cfg,paths,models,count,pilot,ranker,panel,df


def preflight(root,cfg,paths,models,pilot,ranker,panel,base,df):
    from test_recsa_pairclue import tests,paired
    tests()
    controls.preflight(root,cfg,paths,models,pilot,ranker,panel,base)
    assert cfg['control'][0]>=.02 and all(v['value']==0 for v in cfg['observations'])
    letters = models[1].letters.cpu().numpy()
    for j,text in enumerate(panel['bank']):
        # Two real cohorts, natural questions and matching positive controls.
        part = np.r_[0:2048,49152:51200]
        samples = text[part]
        raw = panel['query'][np.r_[0:16,3072:3088]]
        question = np.vstack((raw[:16],samples[:16,:96],raw[16:],samples[-16:,:96]))
        truth = np.r_[np.full(16,-1),0:16,np.full(16,-1),4080:4096]
        paired(samples,question,df,letters,j,truth,damaged=True)
    cfg['observations'] = observations(SPEC,dict(archives=(0,len(paths)),separate=(0,6144),
                 anchors=(0,128),pilots=(0,len(pilot)),coverage=(0,64),decision=(0,10)))


def compute(out,verify,paths,models,ranker,panel,base,df):
    q = panel['query']
    hashes,profiles,current,previous,marks,prices,selected,directories = {},[],[],[],[],[],[],[]
    views = padded = 0
    for b,x in enumerate(panel['bank']):
        old = archive(paths[561],f'search{b}')
        prior = archive(paths[561],f'read{b}',*[k+'_cost' for k in search.BASE])
        index = controls.build(paths,models,b,x)
        profiles.append(index.profile)
        print('Loaded lexical index',b,flush=True)
        z,storage = search.lookup(index,q,df)
        directories.append(storage)
        del index
        print('Allocated and scored pair lookups',b,flush=True)
        key = data.keys(paths,b)
        choices = {k:search.alternate(old['Tree'],z[k]) for k in search.RUN}
        trace = read.rank(models[1],ranker,x,q,key,base['queries'],choices)
        scored,n,m = read.forecast(models,panel,x,key,trace,base)
        views += n
        padded += m
        hashes[f'search{b}'] = protected(out/f'search{b}.npz',dict(**z,**trace),verify)
        hashes[f'read{b}'] = protected(out/f'read{b}.npz',scored,verify)
        truth = panel['truth'][b]
        letters = models[1].letters.cpu().numpy()
        anchors = original.coverage(old,truth,x,letters)
        flags = search.flags(z,x,truth,letters,df)
        for k,alias in [('Mix','Lex'),('Sample','Sample')]:
            flags[k] = np.stack((anchors['Before'],anchors[alias]))
        marks.append(flags)
        current.append({k:v for k,v in z.items() if k.endswith(('_probes','_work')) or k=='offline'})
        previous.append({k:old[k] for k in ('Lex_work','Sample_work')})
        costs,records = {},{}
        for name in (*search.RUN,*search.BASE):
            r,c = (trace,scored) if name in search.RUN else (old,prior)
            costs[name] = c[name+'_cost']
            records[name] = (r[name+'_ids'],r[name+'_choice'])
        prices.append(costs)
        selected.append(records)
        print('Scored all predictions',b,n,m,flush=True)
        del old,trace,z,scored
    work = search.costs(current,previous,profiles,directories,views,padded)
    costs = {k:np.stack([p[k] for p in prices]) for k in prices[0]}
    choices = {k:[np.stack([s[k][i] for s in selected]) for i in (0,1)] for k in selected[0]}
    access = {k:np.stack([s[k] for s in marks]) for k in marks[0]}
    results = stats.assess(panel['truth'],costs,base['recent'],choices,access,work)
    prior = load(paths[561]/'verified.json')['metrics']
    for k in search.BASE:
        for label in stats.SCOPES:
            assert prior[label]['table'][k]==results[label]['table'][k]
    print('Primary and full singles',results['decision'],results['singles'],flush=True)
    return dict(raw=hashes,work=work,metrics=results,decision=results['decision'])


@torch.no_grad()
def main(mode,out,root):
    assert mode in ('preflight','run','verify')
    cfg,paths,models,count,pilot,ranker,panel,df = bind(root)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    common = archive(paths[561],'common')
    if mode=='preflight':
        preflight(root,cfg,paths,models,pilot,ranker,panel,common,df)
        assert data.stream.frozen(models,count,ranker[0])==cfg['frozen']
        write(path,cfg)
        return
    setup = load(path)
    assert all(setup[k]==v for k,v in cfg.items()) and all(z['value']==0 for z in setup['observations'])
    verify = mode=='verify'
    result = compute(out,verify,paths,models,ranker,panel,common,df)
    assert data.stream.frozen(models,count,ranker[0])==cfg['frozen']
    result['setup'] = digest(path)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
