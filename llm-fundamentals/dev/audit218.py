"""F218. Independent CPU reconstruction using saved probabilities and logits."""
from pathlib import Path
import sys

import numpy as np

from audit204 import check_effect, logits_to_scores, read, sha

F204 = '60913c180d9ab6be19d3a38064e15da0dfa074619f3aa6f03a3fce5699d7b39e'
VIEWS = ('Root','Child','Raw')
METHODS = ('Rise4','Mass4','Past4')


def partners(cuts):
    """Pair adjacent entries of independently reconstructed orderings."""
    lookup,sets = {},[]
    rng = np.random.default_rng(218)
    for c in sorted(set(cuts)):
        available = [i for i,x in enumerate(cuts) if x==c]
        order = rng.permutation(available).tolist()
        sizes = [2]*(len(order)//2)
        if len(order)%2:
            sizes[-1] = 3
        start = 0
        for size in sizes:
            group = order[start:start+size]
            start += size
            sets.append(group)
            for a,b in zip(group,group[1:]+group[:1],strict=True):
                assert a!=b and cuts[a]==cuts[b]
                lookup[a] = b
    assert sorted(lookup.values())==list(range(len(cuts)))
    return np.array([lookup[i] for i in range(len(cuts))]),sets


def reconstruct(signal,cuts):
    """Recompute 4-wide sums by shifting separately per head in extended precision."""
    assert signal.shape==(2,2,2,8,sum(cuts)) and signal.min()>=0 and signal.max()<=1
    choices = {k:[] for k in METHODS}
    for c,a in zip(cuts,np.split(signal,np.cumsum(cuts)[:-1],axis=-1),strict=True):
        assert a.sum(-1).max()<=1+1e-7
        past,now = np.moveaxis(a.astype(np.longdouble),2,0)
        for name,heads in zip(METHODS,((now-past).clip(min=0),now,past),strict=True):
            spans = sum(heads[...,j:j+c-3] for j in range(4))
            choices[name].append(np.argmax(spans.sum(axis=2),axis=-1))
    return {k:np.stack(v) for k,v in choices.items()}


def check_locations(rows,starts,row,held,base=None):
    match = None
    f = np.array([v['first'] for v in rows])
    if starts is not None:
        pos = starts.astype(int)
        match = np.zeros_like(pos,dtype=bool)
        touch = np.zeros_like(match)
        for i,r in enumerate(rows):
            word = set(range(r['first'],r['first']+len(r['pair'][0].encode())))
            for m,l in np.ndindex(2,2):
                a = pos[i,m,l]
                assert 0<=a<=r['cut']-4
                opened = set(range(a,a+4))
                match[i,m,l] = word.issubset(opened)
                touch[i,m,l] = not word.isdisjoint(opened)
        counts = np.unique(pos,return_counts=True)
        all_hit = match.reshape(len(rows),4).all(-1)
        dist = [abs(a-f[i]) for i,p in enumerate(pos) for a in p.ravel()]
        expected = dict(total=match.sum(),all_four=all_hit.sum(),crossings=match.sum(0).tolist(),
                        any_four=match.any((1,2)).sum(),strict_despite_miss=(held&~all_hit).sum(),
                        changes_with_recent=(pos[:,:,0]!=pos[:,:,1]).sum(),distinct=len(counts[0]),
                        first_page=(pos<64).sum(),start_zero=(pos==0).sum(),
                        modal_start=counts[0][counts[1].argmax()],modal_count=counts[1].max(),
                        any_overlap=touch.sum(),strict_without_overlap=(held&~touch.any((1,2))).sum(),
                        median_distance=np.median(dist),same_as_root=None if base is None else (pos==base).sum())
        assert row['coverage']==expected
    else:
        assert row['coverage'] is None
    for name,i in [('at48',f==48),('zero',f==0),('other',~np.isin(f,[0,48])),('late',f>=64)]:
        assert row['subsets'][name]==dict(n=i.sum(),strict=held[i].sum(),
            all_four=None if match is None else match[i].all((1,2)).sum())
    return None if match is None else all_hit


def check_cost(record,key,rows):
    """Count each prompt independently. No driver cost functions."""
    costs = []
    for row in rows:
        c,t = row['cut'],row['target']
        n = c//64
        child = c//8 if key.startswith('Child') else 0
        selected = child or (c if key.startswith('Raw') else n)
        extra = 0 if key.startswith('Root') else selected
        encoder,decoder = n*9,n*9+child
        rise = 8*c if key.endswith('Rise4') else 0
        p = 4*t*(t+1)//2
        rect = 17*t*8
        costs.append(dict(archive_bytes=c*1024,root_bytes=n*1024,index_bytes=child*1024,
            storage_bytes=1024*(c+n+child),address_bytes=2,read_bytes=1024*(n+extra+4)+2,
            exact_read_bytes=4096,selector_read_bytes=1024*selected,extra_read_bytes=extra*1024,
            selector_positions=c,expanded=c,expanded_total=c+8*child,encoded_messages=encoder,
            decoded_messages=decoder,ranked_spans=c-3,span_terms=(c-3)*4,
            background_projection_macs=encoder*65*65536,decode_projection_macs=decoder*80*65536,
            background_head_pairs=encoder*256,decode_head_pairs=decoder*256,
            router_projection_macs=15*t*65536,query_causal_pairs=sum(range(t-16,t+1))*8,
            query_rectangle_pairs=rect,provisional_pairs=p,cpu_signal_bytes=128*c,
            scorer_macs=rect*64,provisional_attention_macs=128*p,prior_sum_adds=c*120,
            prior_mean_divisions=c*8,rise_subtractions=rise,rise_rectifications=rise,
            head_sum_adds=c*7,span_sum_adds=(c-3)*3,start_comparisons=c-4,
            transfer_table_bytes_per_story=2*('Transfer' in key)))
    assert record.keys()==costs[0].keys()
    for name in record:
        np.testing.assert_allclose(record[name],np.mean([r[name] for r in costs]),rtol=0,atol=1e-6)


def check_protocol(saved,rows,width):
    n = len(rows)
    c = sum(r['cut'] for r in rows)
    time = [r['target'] for r in rows]
    queries = 8*4*3*sum(sum(range(t-16,t+1)) for t in time)
    rect = 8*4*3*sum(time)*17
    third = 4*4*3*sum(t*(t+1)//2 for t in time)
    roots = sum((r['cut']//64)*2 for r in rows)
    enc,dec = 9*roots,17*roots
    lower,upper = 4*n*2,4*n*2*15
    pairs = 2*4*(lower+upper)*sum(range(1,width+1))
    assert saved==dict(prompts=n*4,stories=n,width=width,lower_sequences=lower,upper_sequences=upper,
        dense_head_pairs=pairs,dense_projection_macs=(24*lower+25*upper)*65536*width,
        encoded_roots=roots,encoded_messages=enc,decoded_messages=dec,
        codec_projection_macs=(enc*65+dec*80)*65536,codec_head_pairs=(enc+dec)*256,
        raw_staged_bytes=2*c*1024,decoded_root_staged_bytes=2*c*1024,root_payload_bytes=roots*1024,
        child_payload_bytes=roots*8192,exact_reload_bytes=n*4*15*4096,signal_tables=n*12,
        ranked_spans=(c-3*n)*36,transfer_table_bytes=2*n,address_bytes=2*4*n*15,
        logits_to_cpu_bytes=upper*4096,logits_to_device_bytes=upper*4096,scores_to_cpu_bytes=upper*8,
        routine_nlogn=False,query_causal_pairs=queries,
        query_rectangle_pairs=rect,provisional_pairs=third,router_projection_macs=12*15*sum(time)*65536,
        cpu_signal_bytes=12*c*128,scorer_macs=64*rect,provisional_attention_macs=128*third)


def check_decision(record,groups,held,complete,medians):
    """Resample by story multiplicities, keeping each pair or triple together."""
    draws = np.random.default_rng(2181).integers(len(groups),size=(5000,len(groups)))
    weights = np.zeros((5000,len(held['Raw'])),dtype=np.int32)
    for k,group in enumerate(groups):
        weights[:,group] = np.count_nonzero(draws==k,axis=1)[:,None]
    den = weights.sum(-1)
    checked = set()
    for view in ('Root','Child','Raw'):
        for rule in ('Mass4','Rise4'):
            main = view+rule
            features = {'Root'+rule,view+'Past4',view+'Transfer'+rule}
            controls = features|{'Early4','Last4','Random4'}
            if view=='Root':
                controls = {'RootPast4','RootTransfer'+rule}
            positive = useful = True
            for other in controls|({'Child'+rule} if view=='Raw' else set()):
                key = main+'-'+other
                checked.add(key)
                for measure,series in [('strict',held),('covered',complete)]:
                    x,y = series[main],series[other]
                    delta = x.astype(np.int32)-y
                    gap = record['contrasts'][key][measure]
                    ci = np.quantile((weights@delta)/den,[.025,.975])
                    np.testing.assert_allclose([gap['gain'],*gap['ci']],[delta.mean(),*ci],atol=1e-12,rtol=0)
                    assert (gap['won'],gap['lost'])==((x&~y).sum(),(~x&y).sum())
                    if other in features or (other in controls and measure=='strict'):
                        positive &= delta.sum()>0
                        useful &= ci[0]>0
            if view=='Root':
                continue
            assert record['checks'][main]==dict(positive=positive,useful=useful,
                count=5*held[main].sum()>=4*held['Oracle4'].sum(),
                influence=medians[main]>=.8*medians['Oracle4'])
            if main=='ChildRise4':
                expected = ('negative' if not positive else ('success' if useful else 'inconclusive'))
                assert record['decision']==expected
    assert checked==set(record['contrasts']) and len(checked)==30


def inspect_bundle(out,record,rows,base,anchors,prior,width=2048,verbose=True):
    cuts = [r['cut'] for r in rows]
    donor,groups = partners(cuts)
    assert record['groups']==groups and record['signals']==sha(out/'signals.npz')
    choices = {}
    with np.load(out/'signals.npz') as data:
        assert set(data.files)=={'Root','Raw','Child','donor'}
        assert data['donor'].dtype==np.dtype('<u2')
        np.testing.assert_array_equal(data['donor'],donor)
        np.testing.assert_array_equal(data['Root'],prior)
        for source in VIEWS:
            direct = reconstruct(data[source],cuts)
            for method,pos in direct.items():
                choices[source+method] = pos
                if source=='Root':
                    np.testing.assert_array_equal(pos,anchors[method])
                if method!='Past4':
                    mixed = pos[donor]
                    choices[source+'Transfer'+method] = mixed
                    for c in set(cuts):
                        eligible = np.array(cuts)==c
                        np.testing.assert_array_equal(np.sort(pos[eligible],0),np.sort(mixed[eligible],0))
    assert len(choices)==15 and set(choices)==set(record['results'])
    held,full,medians,logits = {},{},{},{}
    for k,v in record['references'].items():
        held[k] = check_effect(base[k],v)
        medians[k] = v['memory']['median']
        full[k] = check_locations(rows,None if k in ('Raw','Ordered') else anchors[k],v,held[k])
    assert set(held)=={'Raw','Ordered','Oracle4','Early4','Last4','Random4'}
    if verbose:
        print('selector, strict, all four covered, median old bits, first-page choices, strict off 0/48, stored/read')
    equal = 0
    for k,v in record['results'].items():
        path = out/(k+'.npz')
        assert sha(path)==v['rows']
        method = next(name for name in METHODS if k.endswith(name))
        with np.load(path) as data:
            pos = data['addresses']
            assert pos.dtype==np.dtype('<u2') and pos.shape==(len(rows),2,2)
            np.testing.assert_array_equal(pos,choices[k])
            z = data['logits']
            assert z.shape==(len(rows),2,2,2,4,256) and np.isfinite(z).all()
            p = logits_to_scores(z.astype(float),rows)
            np.testing.assert_allclose(p,data['scores'],rtol=0,atol=1e-7)
            if k=='Root'+method:
                np.testing.assert_allclose(p,base[method],rtol=0,atol=1e-6)
        for other,other_z in logits.items():
            same = pos==choices[other]
            if same.any():
                np.testing.assert_array_equal(z[same],other_z[same])
                equal += int(same.sum())
        logits[k] = z
        held[k] = check_effect(p,v)
        full[k] = check_locations(rows,pos,v,held[k],choices['Root'+method])
        medians[k] = v['memory']['median']
        check_cost(v['cost'],k,rows)
        if verbose:
            print(k,int(held[k].sum()),int(full[k].sum()),round(medians[k],4),
                  v['coverage']['first_page'],v['subsets']['other']['strict'],
                  v['cost']['storage_bytes'],v['cost']['read_bytes'])
    assert record['equal_answers']==equal
    check_decision(record,groups,held,full,medians)
    check_protocol(record['protocol'],rows,width)


def inspect(out,fixture,query):
    if not __debug__:
        raise RuntimeError('Keep assertions on')
    setup = read(out/'setup.json')
    record = read(out/'verified.json')
    assert record==read(out/'scores.json') and record['setup']==sha(out/'setup.json')
    assert setup['query']==sha(query/'verified.json')==sha(query/'scores.json')==F204
    assert setup['auditor']==sha(Path(__file__))
    assert setup['prior_auditor']==sha(Path(__file__).with_name('audit204.py'))
    prior = read(query/'verified.json')
    assert prior['setup']==sha(query/'setup.json') and prior['signals']==sha(query/'signals.npz')
    original = read(fixture/'setup.json')['rows'][256:384]
    rows = record['rows']
    assert rows==prior['rows'] and len(rows)==len(original)==128
    for r,f in zip(rows,original,strict=True):
        assert all(r[k]==v for k,v in f.items())
        assert r['cut']==(r['target']-128)//64*64 and r['first']+4<=r['cut']
    assert setup['strict']==dict(Raw=94,Ordered=0,Oracle4=92,Early4=10,Last4=0,Random4=1,
                                 Rise4=16,Mass4=18,Past4=2,Children=64)
    base,anchors = {},{}
    assert len(prior['results'])==18
    for k,v in prior['results'].items():
        path = query/(k+'.npz')
        assert sha(path)==v['rows']
        if k in setup['strict']:
            with np.load(path) as data:
                base[k] = logits_to_scores(data['logits'].astype(float),rows)
                np.testing.assert_allclose(base[k],data['scores'],rtol=0,atol=1e-7)
                assert check_effect(base[k],v).sum()==setup['strict'][k]
                anchors[k] = data['addresses']
    with np.load(query/'signals.npz') as data:
        inspect_bundle(out,record,rows,base,anchors,data['attention'])
    print('audit passed',record['decision'],record['checks'],record['protocol'])


if __name__=='__main__':
    inspect(*map(Path,sys.argv[1:]))
