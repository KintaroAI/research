"""F555. Bind the same records and models and select from sixteen real candidates."""
import numpy as np

import recsa_blendlist_index as search
import recsa_streamrank as old
import recsa_streamrank_data as data
from recsa_streamrank_stats import evaluate
from recsa_utility_data import archive
from subword_common import HERE,digest,load,observations

SPEC = HERE.parent/'tasks/00543-recsa-blendlist.json'
PIN = '1247efcf1020a3d78f32d3e600a429782d4892823f73571a2123b45def4fcdf9'
MODULES = ('recsa_blendlist','recsa_blendlist_index','recsa_blendlist_data',
           'recsa_blendlist_stats','test_recsa_blendlist','audit555','audit555_search',
           'audit555_stats','audit472')
eq = np.testing.assert_array_equal


def bind(root):
    cfg,paths,*more = data.bind(root)
    p = paths[553] = root/'exp_00553/001_streamrank'
    assert digest(p/'verified.json')==digest(p/'scores.json')==PIN
    assert digest(p/'setup.json')==load(p/'verified.json')['setup']
    ref = load(p/'setup.json')
    assert all(ref[k]==v for k,v in cfg.items())
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg.update(spec_sha256=digest(SPEC))
    cfg['archives']['553'] = PIN
    cfg['code'].update({m:digest(HERE/(m+'.py')) for m in MODULES})
    return cfg,paths,*more


def preflight(root,cfg,paths,models,panels,pilot,packet,order,ranker):
    from test_recsa_blendlist import tests
    tests()
    anchor = paths[553]
    reference = load(anchor/'verified.json')
    original = archive(anchor,'selection')
    fresh = data.proposals(paths,models[1],ranker,packet,order)
    assert set(fresh)==set(original)
    for k,val in fresh.items():
        eq(val,original[k],strict=True)
    old.qualify(root,cfg,paths,models,panels,pilot,packet,order,ranker,fresh)
    assert cfg['control']==load(anchor/'setup.json')['control']
    for name in search.FIXED:
        views = {m:data.select(paths,fresh,name,m,packet,order,panels[name]) for m in data.MODES}
        cache = archive(anchor,name)
        costs = {}
        for k in data.READ:
            costs[k,'Original'] = archive(paths[549],name+'-'+k,'cost')['cost']
            for m in ('Exact','Found'):
                costs[k,m] = cache[m+'_'+k+'_cost']
        eq_rows = np.r_[0:32,3072:3104]
        trace = old.run(models,'Shared',views['Found'],eq_rows)
        original_reader = archive(paths[549],name+'-Shared')
        eq(trace.pop('reference'),original_reader['reference'][eq_rows])
        eq(trace['read'][:,0],original_reader['read'][eq_rows,0])
        trace['read'] = trace['read'][:,1:]
        for k,val in trace.items():
            eq(val,cache['Found_Shared_'+k][eq_rows])
        assert evaluate(name,panels[name],views,costs)==reference['metrics'][name]
    q = packet['active'][order,224:320]
    rows = np.vstack((packet['active'][:,:128],packet['fill']))
    cfg['indexes'] = []
    for b,bank in enumerate(packet['bank']):
        route = archive(paths[542],f'b{b}-routes')
        z,size = search.prepare(rows[bank],route,models[1].letters.cpu().numpy(),q,True)
        eq(z['visited'].shape,(32,87))
        eq(z['Lex'].shape,(32,16))
        cfg['indexes'].append(size)
        print('Recovered full beam and lexical anchors on bank',b,flush=True)
    cfg['observations'] = observations(SPEC,dict(dependencies=(0,len(paths)),separate=(0,3072),
            anchors=(0,12288),readers=(0,128),pilots=(0,len(pilot)),search=(0,64),decision=(0,10)))


def pick(ids,scores):
    return np.take_along_axis(ids,np.argsort(-scores,axis=1,kind='stable')[:,:2],axis=1)


def propose(writer,ranker,records,q,route,prior,b):
    """No source labels, targets or future observations enter these comparisons."""
    z,space = search.prepare(records,route,writer.letters.cpu().numpy(),q)
    n = str(b)
    ids = search.assemble(z.pop('Tree'),z.pop('Lex'),prior['Even_'+n+'_ids'],prior['RareKeys_'+n+'_ids'])
    a,bvec = data.reader.encode(writer,records[:,:64]),data.reader.encode(writer,records[:,64:])
    key,v = route['key'],route['v']
    eq(key,data.reader.combine(bvec,a))
    used = np.unique(np.vstack(list(ids.values())))
    z['halves'] = np.stack((a[used],bvec[used]),1)
    for name,row in ids.items():
        assert row.shape==(3072,16) and row.min()>=0 and row.max()<49152
        assert (np.diff(np.sort(row,axis=1),axis=1)>0).all()
        if name in search.FIXED:
            selected = prior[name+'_'+n+'_Found']
        elif name=='Exact':
            values = data.exact(key,v,row)
            selected = pick(row,values)
            z['cosine'] = values
        else:
            features = data.features(records,q,(key,a,bvec),v,writer.prior,writer.letters,row)
            values = data.compare(ranker,features)
            selected = pick(row,values)
            z[name+'_features'] = features
            z[name+'_values'] = values
        z[name+'_ids'] = row
        z[name+'_choice'] = selected
    return z,space


def proposals(paths,models,packet,order,ranker):
    q = packet['active'][order,224:320]
    material = np.vstack((packet['active'][:,:128],packet['fill']))
    prior = archive(paths[553],'selection')
    raw,banks,half,full = {},[],[],[]
    for b,bank in enumerate(packet['bank']):
        route = archive(paths[542],f'b{b}-routes')
        eq(route['v'],data.reader.encode(models[1],q))
        z,space = propose(models[1],ranker,material[bank],q,route,prior,b)
        half.append(z['work'])
        full.append(route['work'])
        banks.append(space)
        raw.update({f'{b}_'+k:v for k,v in z.items()})
        print('Finished search and ranking on bank',b,flush=True)
    return raw,search.work(banks,half,full)


def collect(raw,paths,packet,order,panel):
    # Score support after all choices are frozen. Use original folded cosines.
    table,views = {},{}
    for k in (*search.NEW,*search.FIXED):
        for b in range(2):
            for field in ('ids','choice'):
                table[f'{k}_{b}_{field}'] = raw[f'{b}_{k}_{field}']
        views[k] = data.select(paths,table,k,'choice',packet,order,panel)
        views[k]['ids'] = np.vstack([table[f'{k}_{b}_ids'] for b in range(2)])
    return views
