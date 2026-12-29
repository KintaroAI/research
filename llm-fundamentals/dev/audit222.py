"""F222. Independent CPU recount from F218 probabilities and archived candidate logits."""
from pathlib import Path
import sys

import numpy as np

from audit204 import check_effect, logits_to_scores, read, sha
from audit218 import F204, partners

F218 = '16e39c29eb9e03bee2ea731358593d3d8735e83d817c3880633e944961edb5f1'
PRIOR = dict(Raw=94, Ordered=0, Oracle4=92, Early4=10, Early64=87,
             ChildRise4=26, ChildTransferRise4=9)
BUDGETS = (4, 8, 16, 32, 64)
WIDTHS = {f'{rule}{n}': n for n in BUDGETS for rule in ('ChildRise', 'ChildTransferRise', 'Early')}
WIDTHS['Window16'] = 16


def rank(heads):
    """One crossing. Sort legal windows once, accepting only untouched positions."""
    before, last = heads
    rise = sum(np.clip(q-p, 0., None) for p,q in zip(before, last, strict=True))

    def spans(size):
        # Each interval has a separate FP64 sum. Stable order breaks ties by start.
        return [rise[i:i+size].sum() for i in range(len(rise)-size+1)]

    four = spans(4)
    taken, chosen = set(), []
    for start in sorted(range(len(four)), key=four.__getitem__, reverse=True):
        cells = range(start, start+4)
        if taken.isdisjoint(cells):
            taken.update(cells)
            chosen.append(start)
            if len(chosen)==16:
                break
    assert len(taken)==64
    wide = spans(16)
    return chosen, max(range(len(wide)), key=wide.__getitem__)


def reconstruct(signal, cuts, donor):
    """Rebuild all lists using only the active F218 attention and transfer map."""
    n = len(cuts)
    assert signal.dtype==np.float64 and signal.shape==(2,2,2,8,sum(cuts))
    assert np.isfinite(signal).all() and signal.min()>=0 and signal.max()<=1
    assert all(c>=128 and c%64==0 and c<65536 for c in cuts)
    expected,_ = partners(cuts)
    np.testing.assert_array_equal(donor, expected)
    greedy = np.empty((n,2,2,16), dtype=int)
    contiguous = np.empty((n,2,2,1), dtype=int)
    for i,part in enumerate(np.split(signal, np.cumsum(cuts)[:-1], axis=-1)):
        assert part.sum(-1).max()<=1+1e-7
        for m,l in np.ndindex(2,2):
            greedy[i,m,l],contiguous[i,m,l,0] = rank(part[m,l])
    picks = {'Window16':contiguous}
    for b in BUDGETS:
        direct = greedy[...,:b//4]
        picks[f'ChildRise{b}'] = direct
        picks[f'ChildTransferRise{b}'] = direct[expected]
        picks[f'Early{b}'] = np.zeros_like(contiguous)
    assert picks.keys()==WIDTHS.keys()
    return picks


def check_locations(rows, starts, b, info, won):
    """Check the entire union. A name can straddle neighboring reads."""
    n = len(rows)
    k = starts.shape[-1]
    assert starts.shape==(n,2,2,k) and k in (1,b//4)
    width = b//k
    opened = np.empty((n,2,2,b),dtype=int)
    covered = np.empty((n,2,2),dtype=bool)
    touched = np.empty_like(covered)
    for i,r in enumerate(rows):
        word = set(range(r['first'], r['first']+len(r['pair'][0].encode())))
        for m,l in np.ndindex(2,2):
            selected = {int(s)+j for s in starts[i,m,l] for j in range(width)}
            assert len(selected)==b and min(selected)>=0 and max(selected)<r['cut']
            opened[i,m,l] = sorted(selected)
            covered[i,m,l] = word<=selected
            touched[i,m,l] = not word.isdisjoint(selected)
    all_four = covered.all((1,2))
    page = opened<64
    expected = dict(total=covered.sum(), crossings=covered.sum(0).tolist(), all_four=all_four.sum(),
                    any_four=covered.any((1,2)).sum(), any_overlap=touched.sum(),
                    strict_despite_miss=(won&~all_four).sum(),
                    strict_without_overlap=(won&~touched.any((1,2))).sum(),
                    changes_with_recent=(opened[:,:,0]!=opened[:,:,1]).any(-1).sum(),
                    first_page_positions=page.sum(), first_page_crossings=page.any(-1).sum(),
                    only_first_page=page.all(-1).sum(), start_zero=(opened[...,0]==0).sum())
    assert info['coverage']==expected, (info['coverage'],expected)
    first = np.array([r['first'] for r in rows])
    masks = dict(zero=first==0, at48=first==48, other=~np.isin(first,[0,48]), late=first>=64)
    assert info['subsets']=={key:dict(n=v.sum(),strict=won[v].sum(),all_four=all_four[v].sum())
                             for key,v in masks.items()}
    return all_four,opened


def check_cost(record, key, rows):
    """Charge every story separately, including child selection on donor stories."""
    b = WIDTHS[key]
    search = not key.startswith('Early')
    size = 4 if key.startswith('Child') else b
    picks = b//size
    costs = []
    for row in rows:
        c,t = row['cut'],row['target']
        n = c//64
        child = 8*n if search else 0
        encoder,decoder = n*9,n*9+child
        active = c if search else 0
        pairs = 4*t*(t+1)//2 if search else 0
        rect = 17*t*8 if search else 0
        options = c-size+1 if search else 0
        costs.append(dict(archive_bytes=c*1024,root_bytes=n*1024,index_bytes=child*1024,
            storage_bytes=1024*(c+n+child),address_bytes=2*picks,read_bytes=1024*(n+child+b)+2*picks,
            exact_read_bytes=b*1024,selector_read_bytes=1024*child,extra_read_bytes=1024*child,
            selector_positions=active,expanded=c,expanded_total=c+8*child,encoded_messages=encoder,
            decoded_messages=decoder,ranked_spans=options,span_terms=options*size,
            background_projection_macs=encoder*65*65536,decode_projection_macs=decoder*80*65536,
            background_head_pairs=encoder*256,decode_head_pairs=decoder*256,
            router_projection_macs=15*t*65536*search,query_causal_pairs=sum(range(t-16,t+1))*8*search,
            query_rectangle_pairs=rect,provisional_pairs=pairs,cpu_signal_bytes=128*active,
            scorer_macs=rect*64,provisional_attention_macs=128*pairs,prior_sum_adds=active*120,
            prior_mean_divisions=active*8,rise_subtractions=active*8,rise_rectifications=active*8,
            head_sum_adds=active*7,span_sum_adds=options*(size-1),start_comparisons=max(0,options-1)*picks,
            transfer_table_bytes_per_story=2*('Transfer' in key)))
    assert record.keys()==costs[0].keys()
    for k,v in record.items():
        np.testing.assert_allclose(v,np.mean([r[k] for r in costs]),rtol=0,atol=1e-6,err_msg=key+'/'+k)


def check_protocol(saved, rows, width):
    """Count the shared write and both lower passes. Reuse the archived Child table."""
    n = len(rows)
    cuts = [r['cut'] for r in rows]
    states = sum(cuts)
    roots = sum(2*(c//64) for c in cuts)
    messages = 9*roots
    lower,upper = 8*n,8*n*len(WIDTHS)
    starts = sum((b//4 if k.startswith('Child') else 1) for k,b in WIDTHS.items())
    small = sum(c-3 for c in cuts)
    wide = sum(c-15 for c in cuts)
    expected = dict(prompts=n*4,stories=n,width=width,lower_sequences=lower,upper_sequences=upper,
        dense_head_pairs=8*(lower+upper)*sum(range(1,width+1)),
        dense_projection_macs=(24*lower+25*upper)*65536*width,
        encoded_roots=roots,encoded_messages=messages,decoded_messages=messages,
        codec_projection_macs=messages*(65+80)*65536,codec_head_pairs=messages*2*256,
        raw_staged_bytes=2*states*1024,decoded_root_staged_bytes=2*states*1024,
        root_payload_bytes=roots*1024,child_payload_bytes=0,
        exact_reload_bytes=4*n*sum(WIDTHS.values())*1024,signal_tables=4*n,cpu_signal_bytes=4*128*states,
        ranked_spans=4*(small+wide),span_sum_adds=4*(3*small+15*wide),
        start_comparisons=4*(16*(small-n)+wide-n),transfer_table_bytes=2*n,address_bytes=4*n*starts*2,
        logits_to_cpu_bytes=upper*4096,logits_to_device_bytes=upper*4096,scores_to_cpu_bytes=upper*8,
        routine_nlogn=False,query_causal_pairs=0,query_rectangle_pairs=0,provisional_pairs=0,
        router_projection_macs=0,scorer_macs=0,provisional_attention_macs=0)
    assert saved==expected, (saved,expected)


def check_decision(record, groups, held, complete, medians):
    """Recount 18 contrasts using shared multiplicities for stories within each donor group."""
    n = len(held['Oracle4'])
    assert sorted(i for group in groups for i in group)==list(range(n))
    draws = np.random.default_rng(222).integers(len(groups),size=(5000,len(groups)))
    weights = np.empty((5000,n),dtype=np.int32)
    for k,members in enumerate(groups):
        weights[:,members] = (draws==k).sum(1)[:,None]
    den = weights.sum(1)
    checks = record['checks']
    assert checks.keys()==WIDTHS.keys()
    oracle = int(held['Oracle4'].sum())
    for name in WIDTHS:
        wins = int(held[name].sum())
        count = 5*wins >= 4*oracle
        influence = medians[name]>=.8*medians['Oracle4']
        assert checks[name]==dict(count=count,influence=influence,practical=count and influence,
                                  fraction=wins/oracle if oracle else None)
    expected = set()
    primary = []
    for b in BUDGETS:
        name = f'ChildRise{b}'
        controls = {f'ChildTransferRise{b}',f'Early{b}'}
        extra = {'Window16'} if b==16 else set()
        if b>4:
            extra.update(('ChildRise4',f'ChildRise{b//2}'))
        for other in sorted(controls|extra):
            key = name+'-'+other
            expected.add(key)
            for metric,series in [('strict',held),('covered',complete)]:
                x,y = series[name],series[other]
                diff = x.astype(np.int32)-y
                lo,hi = np.quantile((weights@diff)/den,[.025,.975])
                facts = record['contrasts'][key][metric]
                np.testing.assert_allclose([facts['gain'],*facts['ci']],[diff.mean(),lo,hi],
                                           rtol=0,atol=1e-12,err_msg=key+'/'+metric)
                assert (facts['won'],facts['lost'],facts['shared'])==(
                    (x&~y).sum(),(~x&y).sum(),(x&y).sum())
                if b==16 and other in controls and metric=='strict':
                    primary.append((diff.sum(),lo))
    assert set(record['contrasts'])==expected and len(expected)==18 and len(primary)==2
    if any(n<=0 for n,_ in primary):
        verdict = 'negative'
    elif all(lo>0 for _,lo in primary):
        verdict = 'success'
    else:
        verdict = 'inconclusive'
    assert record['decision']==verdict


def scores(path, rows):
    """Recompute log probabilities for both candidate lengths from all four crossings."""
    with np.load(path) as data:
        logits = data['logits']
        assert logits.shape==(len(rows),2,2,2,4,256) and np.isfinite(logits).all()
        values = logits_to_scores(logits.astype(np.float64), rows)
        assert np.isfinite(values).all() and data['scores'].shape==values.shape
        np.testing.assert_allclose(values,data['scores'],rtol=0,atol=1e-7)
        return values,logits,data['addresses']


def median_effect(values):
    signs = values[...,0]-values[...,1]
    return np.median((signs[:,0]-signs[:,1]).mean(1)/2)


def inspect_bundle(out,record,rows,base,signal,donor,width=2048,verbose=True):
    cuts = [r['cut'] for r in rows]
    expected,groups = partners(cuts)
    np.testing.assert_array_equal(donor,expected)
    assert record['groups']==groups
    chosen = reconstruct(signal,cuts,donor)
    assert chosen.keys()==record['results'].keys()
    assert set(record['references'])=={'Raw','Ordered','Oracle4'}
    held,covered,medians = {},{},{}
    for k,summary in record['references'].items():
        held[k] = check_effect(base[k],summary)
        medians[k] = median_effect(base[k])
    if verbose:
        print('arm, strict, all four covered, median old bits, first-page positions, stored and read bytes')
    same_count = 0
    answered = {}
    for name,b in WIDTHS.items():
        item = record['results'][name]
        path = out/(name+'.npz')
        assert sha(path)==item['rows']
        p,z,starts = scores(path,rows)
        assert starts.dtype==np.dtype('<u2')
        np.testing.assert_array_equal(starts,chosen[name],err_msg=name)
        if name in base:
            np.testing.assert_allclose(p,base[name],rtol=0,atol=1e-6,err_msg=name)
        held[name] = check_effect(p,item)
        medians[name] = median_effect(p)
        covered[name],opened = check_locations(rows,starts,b,item,held[name])
        # Group by number of opened states. Order and partition of the union are immaterial.
        for prev,logits in answered.setdefault(b,[]):
            same = (opened==prev).all(-1)
            same_count += int(same.sum())
            if same.any():
                np.testing.assert_array_equal(z[same],logits[same])
        answered[b].append((opened,z))
        check_cost(item['cost'],name,rows)
        if verbose:
            print(name,int(held[name].sum()),int(covered[name].sum()),round(float(medians[name]),4),
                  item['coverage']['first_page_positions'],item['cost']['storage_bytes'],item['cost']['read_bytes'])
    assert same_count==record['equal_answers']
    check_protocol(record['protocol'],rows,width)
    check_decision(record,groups,held,covered,medians)


def check_setup(setup):
    here = Path(__file__).resolve().parent
    for file,key in [('summary_budget','driver'),('summary_detail','detail_driver'),
                     ('summary_query','query_driver'),('summary_history','history_driver'),
                     ('audit222','auditor'),('audit218','detail_auditor'),('audit204','prior_auditor')]:
        assert setup[key]==sha(here/(file+'.py'))
    path = here.parent/'tasks/00210-summary-budget.json'
    spec = read(path)
    assert setup['spec_sha256']==sha(path) and spec['plan_sha256']==sha(path.with_suffix('.md'))
    rules = spec['input']+spec['control']+spec['measurement']
    for gate,obs in zip(rules,setup['observations'],strict=True):
        assert (gate['metric'],gate['group'])==(obs['metric'],obs['group'])
        x,y = obs['value'],gate['limit']
        assert obs['count']>=gate['min_count'] and np.isfinite(x)
        assert {'==':x==y,'<=':x<=y}[gate['op']]
    assert setup['strict']==PRIOR


def inspect(out,fixture,query,detail):
    if not __debug__:
        raise RuntimeError('Keep assertions on')
    setup,record = read(out/'setup.json'),read(out/'verified.json')
    assert record==read(out/'scores.json') and record['setup']==sha(out/'setup.json')
    check_setup(setup)
    assert setup['fixture']==sha(fixture/'verified.json')
    assert read(fixture/'verified.json')['setup']==sha(fixture/'setup.json')
    original = read(fixture/'setup.json')['rows'][256:384]
    rows = record['rows']
    assert len(rows)==len(original)==128
    for r,f in zip(rows,original,strict=True):
        assert all(r[k]==v for k,v in f.items())
        assert r['cut']==64*((r['target']-128)//64) and r['first']+4<=r['cut']
    assert {len(a['pair'][0]) for a in rows}=={3,4}
    base,locations = {},{}
    for path,key,pin,n in [(query,'query',F204,18),(detail,'detail',F218,15)]:
        assert setup[key]==sha(path/'verified.json')==sha(path/'scores.json')==pin
        prior = read(path/'verified.json')
        assert prior['setup']==sha(path/'setup.json') and rows==prior['rows']
        # The new setup must describe the same inputs, model and environment.
        renamed = dict(driver=key+'_driver',spec_sha256=key+'_spec',auditor=key+'_auditor')
        for field,value in read(path/'setup.json').items():
            if field not in ('strict','observations'):
                assert setup[renamed.get(field,field)]==value, (key,field)
        assert prior['signals']==sha(path/'signals.npz') and len(prior['results'])==n
        for name,item in prior['results'].items():
            file = path/(name+'.npz')
            assert sha(file)==item['rows']
            if name in PRIOR:
                values,_,places = scores(file,rows)
                assert check_effect(values,item).sum()==PRIOR[name] and name not in base
                base[name],locations[name] = values,places
    assert base.keys()==PRIOR.keys() and median_effect(base['Oracle4'])>0
    history = read(detail/'verified.json')
    assert history['groups']==record['groups'] and history['signals']==record['signals']
    with np.load(detail/'signals.npz') as data:
        signal,donor = data['Child'],data['donor']
    assert donor.dtype==np.dtype('<u2')
    for name in ('Early4','Early64','ChildRise4','ChildTransferRise4'):
        with np.load(out/(name+'.npz')) as data:
            np.testing.assert_array_equal(data['addresses'][...,0],locations[name])
    inspect_bundle(out,record,rows,base,signal,donor)
    for rival in ('Early16','ChildTransferRise16','Window16','ChildRise4'):
        print('ChildRise16 minus',rival,record['contrasts']['ChildRise16-'+rival])
    print('audit passed',record['decision'],record['checks']['ChildRise16'],record['protocol'])


if __name__=='__main__':
    inspect(*map(Path,sys.argv[1:]))
