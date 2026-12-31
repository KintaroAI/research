"""F533. Frozen recursive search on F528, followed by one fixed virtual-age read."""
from pathlib import Path
import sys
import numpy as np
import torch
import recsa_merger as tree
import recsa_openroute as route
from recsa_openstats import qualifies,strict,counts
from recsa_branchmass import MODES,ORDERS,compare
from recsa_mining import save
from subword_common import HERE,load,digest,write,observations,vector

SPEC = HERE.parent/'tasks/00521-recsa-branchread.json'
MODULES = ['recsa_branchread','recsa_branchmass','test_recsa_branchread','audit533','audit519_search']
eq = np.testing.assert_array_equal


def sources(root):
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg = dict(spec_sha256=digest(SPEC),torch=torch.__version__,numpy=np.__version__,
               device=torch.cuda.get_device_name(),code={m:digest(HERE/(m+'.py')) for m in MODULES})
    files = {}
    names = [(435,'length'),(441,'locate'),(520,'mining'),(526,'keyprior'),
             (528,'openings'),(529,'branch')]
    for n,stem in names:
        path = files[n] = root/f'exp_{n:05d}/001_{stem}'
        old = load(path/'setup.json')
        r = load(path/'verified.json')
        assert r==load(path/'scores.json') and digest(path/'setup.json')==r['setup']
        if n!=435:
            assert r['raw']==digest(path/'outputs.npz')
        for k,v in old['code'].items():
            assert digest(HERE/(k+'.py'))==v
            cfg['code'][k] = v
        cfg['f'+str(n)] = digest(path/'verified.json')
    assert old['001_mining']==cfg['f520']
    f = files[528]
    earlier = load(f/'setup.json')
    for k in ('f441','f520','f526','f435','device'):
        assert cfg[k]==earlier[k]
    assert digest(f/'source.json')==earlier['source']
    assert digest(f/'panel.npz')==load(f/'source.json')['panel']
    assert digest(f/'pilot.npz')==earlier['pilot']
    state = files[529]/'Residual-4096.pt'
    assert digest(state)==r['files'][state.name]
    model = tree.Merge('Residual')
    model.load_state_dict(torch.load(state,weights_only=True,map_location='cpu'))
    cp = files[435]/'DenseLong-16384.pt'
    assert digest(cp)==load(files[435]/'verified.json')['DenseLong']['states'][-1]
    from recsa_eval import load_reader
    reader = load_reader(cp)
    sample = dict(np.load(f/'panel.npz'))
    pilot,panel = [{k:v[ix] for k,v in sample.items()} for ix in (slice(0,32),slice(32,None))]
    with np.load(f/'outputs.npz') as z:
        raw = {k:z[k] for k in z if not k.startswith(('Base','Common'))}
    return cfg,files,model.eval(),reader,pilot,panel,raw


def changed(view,learner):
    """Only locator vectors and record boundaries are visible to the query."""
    ranks = {k:[] for k in MODES}
    work = {k:[] for k in MODES}
    budget = []
    bounds = view['borders']
    for i,(l,r) in enumerate(zip(bounds[:-1],bounds[1:],strict=True)):
        bank,query = view['Hard_keys'][l:r],view['Hard_queries'][i]
        path,order = tree.levels(bank,'Group',0)
        residual = tree.messages(learner,path)
        eq(residual[-1],bank[order])
        budget.append([sum(len(v) for _,v in path[:-1]),sum(len(v) for _,v in path),
                       sum(ch.nbytes+v.nbytes for ch,v in path)+order.nbytes,
                       sum(int((ch[:,1]>=0).sum()) for ch,_ in path[1:])])
        for arm in MODES:
            index = path if arm=='Mean' else tree.replace(path,residual,arm=='Damaged')
            ids,cost = tree.search((index,order),query)
            ranks[arm].append(ids+l)
            work[arm].append(cost)
    values = dict(layout=np.asarray(budget))
    for arm in MODES:
        values[arm+'Raw_idx'] = np.asarray(ranks[arm])
        values[arm+'_work'] = np.asarray(work[arm])
    return values


def corrected(ids,leaves,queries,value):
    # Only rerank the eight finalists. Preserve the previous order on ties.
    dot = (leaves[ids].astype(float)@queries[...,None])[...,0]
    order = np.argsort(-(dot/.07+value[ids]),axis=1,kind='stable')
    return np.take_along_axis(ids,order,axis=1)


def replay(files,learner):
    with np.load(files[520]/'outputs.npz') as f:
        v = {k:f[k] for k in ('Hard_keys','Hard_queries','borders','positions','cue')}
    raw = changed(v,learner)
    with np.load(files[529]/'outputs.npz') as prev:
        for m in MODES:
            eq(raw[m+'Raw_idx'],prev[m+'_idx'])
            eq(raw[m+'_work'],prev[m+'_work'])
    for m,n in [('Mean',199),('Residual',240)]:
        found = v['positions'][raw[m+'Raw_idx']]//8==v['cue'][:,None]//8
        assert found.any(1).sum()==n
    print('Training-study beam controls reproduced',flush=True)


def verify_inputs(files,panel,old):
    with np.load(files[441]/'pairs.npz') as source:
        lex = {k:source[k] for k in ('complete','labels','both','start','end')}
    rebuilt = route.visible(panel,lex)
    for k in rebuilt:
        eq(rebuilt[k],old[k])
    where = route.known_ids(rebuilt,panel['cue'])
    from recsa_priorrank import feature
    eq(feature(rebuilt['key'][where],lex)>=4,np.arange(384)%2==0)
    assert sum(strict(old['HardGroupRaw_scores']))==95


def qualify(reader,files,pilot,panel,old):
    controls = route.forecasts(reader,pilot,route.requests(pilot,{},True))
    with np.load(files[528]/'pilot.npz') as prev:
        for k,v in controls.items():
            eq(v,prev[k])
    values = [counts(strict(controls[k+'_scores'])) for k in ('Oracle','Wrong')]
    assert qualifies(*values)
    group = {k:v[:8] for k,v in panel.items()}
    subset = {'HardGroup'+s:old['HardGroup'+s+'_slots'][:8] for s in ORDERS}
    current = route.forecasts(reader,group,subset)
    for k,v in current.items():
        if k!='unique':
            eq(v,old[k][:8])
    return values


def baseline(panel,old):
    anchor = {k:panel[k] for k in ('q','cue','tgt')}
    anchor['positions'],anchor['borders'] = old['positions'],old['borders']
    pairs = [('Age4','Age4'),('Oracle','Oracle')]
    for term in ORDERS:
        for name,base in [('Mean','Group'),('Scan','Full')]:
            pairs.append((name+term,'Hard'+base+term))
            anchor[name+term+'_idx'] = old['Hard'+base+term]
    for m,k in pairs:
        for suffix in ('_slots','_first','_scores'):
            anchor[m+suffix] = old[k+suffix]
    return anchor


@torch.no_grad()
def main(mode,out,root):
    assert __debug__ and mode in ('preflight','run','verify')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.36)
    cfg,files,learner,reader,pilot,panel,old = sources(root)
    before = (vector(learner),vector(reader))
    verify_inputs(files,panel,old)
    out.mkdir(parents=True,exist_ok=True)
    path = out/'setup.json'
    control = mode=='preflight'
    if control or mode=='verify':
        replay(files,learner)
        cfg['controls'] = qualify(reader,files,pilot,panel,old)
    if control:
        from test_recsa_branchread import fixtures
        fixtures()
        # For setup verify only Mean on this panel.
        scores = route.tree.lookup(old['Hard_keys'],old['Hard_queries'],old['borders'],0,'Group')
        eq(scores[0],old['HardGroupRaw'])
        eq(scores[1],old['Hard_work'])
        eq(corrected(scores[0],old['Hard_keys'],old['Hard_queries'],old['value']),old['HardGroupKey'])
        ok = old['positions'][scores[0]]//8==panel['cue'][:,None]//8
        assert ok[:,0].sum()==123 and ok.any(1).sum()==210
        for net,x in zip((learner,reader),before):
            assert torch.equal(vector(net),x)
        cfg['observations'] = observations(SPEC,dict(archives=(0,6),visibility=(0,384),
            parent=(0,384),search=(0,384),reader=(0,16),pilot=(0,32),consistency=(0,4),gates=(0,4)))
        write(path,cfg)
        print('F529, F528, reader controls and paired tests passed',flush=True)
        return
    setup = load(path)
    assert all(setup[k]==v for k,v in cfg.items()) and all(g['value']==0 for g in setup['observations'])
    params = changed({k:old[k] for k in ('borders','Hard_keys','Hard_queries')},learner)
    for arm in MODES:
        params[arm+'Key_idx'] = corrected(params[arm+'Raw_idx'],old['Hard_keys'],old['Hard_queries'],old['value'])
    eq(params['Mean_work'],old['Hard_work'])
    a = baseline(panel,old)
    for term in ORDERS:
        eq(params['Mean'+term+'_idx'],a['Mean'+term+'_idx'])
    a.update(params)
    choices = {'Residual'+s:route.address(panel['q'],a['positions'][a['Residual'+s+'_idx'][:,0]]) for s in ORDERS}
    output = route.forecasts(reader,panel,choices)
    a.update(output)
    for net,x in zip((learner,reader),before):
        assert torch.equal(vector(net),x)
    result = compare(a)
    result.update(physical=int(output['unique']),model=int(before[0].numel()),setup=digest(path),
                  raw=save(out/'outputs.npz',a,mode=='verify'))
    print(result['decision'],result['work'],flush=True)
    if mode=='verify':
        assert result==load(out/'scores.json')
    write(out/('verified.json' if mode=='verify' else 'scores.json'),result)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
