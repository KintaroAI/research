"""F00070. Two frozen private Transformer banks, one causal probability of the later bank."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import endings_in_context as f46
import network_overlap as overlap
import private_decoder as decoder
import small_networks as f42
import two_paths as filter25


SOURCE = 'dd12489469748d2e530d6ae42ae773c5957bc96927bb5181adbf5942895a64e8'
LENGTH = 65536
HAZARD = 1/256
TAGS = ('S4','G4')
NAMES = ('S4','G4','Equal','Hard','Filter','Labeled')
FIELDS = NAMES + ('prior','hard_G4')
SYMBOLS = ' abcdefghijklmnopqrstuvwxyz'


def stream(probes, width, first):
    """Keep chronological order in each text. Truncate just its last character."""
    assert first in 'SG' and len(first)==1 and LENGTH % width == 0
    order = 'SG' if first=='S' else 'GS'
    raw = b''.join(probes[k][i:i+width] for i in range(0,LENGTH,width) for k in order)
    labels = np.tile(np.repeat([int(k=='G') for k in order],width),LENGTH//width).astype(np.uint8)
    assert len(raw)==len(labels)==2*LENGTH
    return raw, labels


def load(folder):
    ref = json.loads((folder/'summary.json').read_text())
    assert f46.digest(folder/'summary.json') == SOURCE
    for name, digest in ref['code'].items():
        assert f46.digest(Path(__file__).with_name(name)) == digest
    raw_train, probes, meta = f42.text.corpora()
    table = f42.dispatch()
    assert ref['data'] == meta and ref['table'] == f42.te.digest(table.tobytes())
    manifest = {k:v for v,k in (row.split('  ',1) for row in (folder/'SHA256SUMS').read_text().splitlines())}
    for name in ['summary.json', *(f'{n}{suffix}' for n in (200,20000) for suffix in
                                     ('.npz','-S4.pt','-G4.pt'))]:
        assert f46.digest(folder/name) == manifest[name]
    return ref, raw_train, probes, table


def checkpoints(folder,n,ref):
    banks = []
    for tag in TAGS:
        saved = torch.load(folder/f'{n}-{tag}.pt',map_location='cpu',weights_only=True)
        assert set(saved)=={'weights','steps'}
        for key,value in saved.items():
            assert f42.hash_tensor(value) == ref['arms'][str(n)]['state'][tag][key]
        x = saved['weights']
        assert x.shape==(n,3935) and x.dtype==torch.float32
        banks.append(x)
    return banks


@torch.inference_mode()
def forecast(x, table, banks):
    """No target or source argument. Every query uses exactly eight preceding symbols."""
    assert x.ndim==2 and x.shape[1]==8
    routes = table[f42.suffix(x)]//(20000//len(banks[0]))
    indices = torch.from_numpy(routes)
    inputs = torch.from_numpy(x)
    logloss = np.empty((len(x),2,27),np.float64)
    for j,weights in enumerate(banks):
        assert weights.shape == banks[0].shape
        for start in range(0,len(x),768):
            sl = slice(start,start+768)
            logits = decoder.forward(weights.index_select(0,indices[sl]),inputs[sl])
            logloss[sl,j] = (-logits.double().log_softmax(-1)/np.log(2.)).numpy()
    assert np.isfinite(logloss).all() and np.all(logloss>=0)
    np.testing.assert_allclose(np.exp2(-logloss).sum(2),1.,atol=1e-12,rtol=0.)
    return logloss


def observed(distributions, targets):
    return distributions[np.arange(len(targets)),:,targets]


def pure(folder,n,banks,probes,table,reference):
    result = {}
    with np.load(folder/f'{n}.npz',allow_pickle=False) as archive:
        for source in 'SG':
            rows = f42.samples(probes[source])
            values = observed(forecast(rows[:,:8],table,banks),rows[:,8])
            for j,tag in enumerate(TAGS):
                key = tag+'-'+source
                delta = float(abs(values[:,j]-archive[key]).max())
                mean = float(values[:,j].mean())
                assert delta <= .0002 and abs(mean-reference['checks'][tag][source]) < .00001
                result[key] = dict(n=len(rows),max_error=delta,mean=mean)
    return result


def predict(cost):
    """The pre-observation prior is a function of earlier losses only."""
    w = filter25.filter_prior(cost,switch=HAZARD)
    hard = w > .5
    result = dict(S4=cost[:,0],G4=cost[:,1],Equal=filter25.mix_loss(cost,.5),
                  Hard=cost[np.arange(len(cost)),hard.astype(int)],Filter=filter25.mix_loss(cost,w),
                  prior=w,hard_G4=hard)
    assert all(np.isfinite(v).all() for v in result.values())
    return result


def histories(training, common):
    """Count distinct observed answers per training history with one bit per symbol."""
    answers = []
    for source in 'SG':
        x, y = training[source]
        pos = np.searchsorted(common,x)
        present = pos < len(common)
        present[present] = common[pos[present]] == x[present]
        mask = np.zeros(len(common),np.uint32)
        np.bitwise_or.at(mask,pos[present],np.uint32(1) << y[present].astype(np.uint32))
        answers.append(mask)
    s,g = answers
    conflict = (s!=0) & (g!=0) & ((s&g)==0)
    compatible = (s!=0) & (s==g)
    return {'conflict':common[conflict], 'compatible':common[compatible]}


def training_codes(raw):
    result = {}
    for k in 'SG':
        rows = f42.samples(raw[k])
        result[k] = overlap.code(rows,8),rows[:,8].copy()
    return result


def context_test(values, ids, labels, intact, keys):
    """Equal weight per history per source, independent of the number of repetitions."""
    result = {'histories':len(keys)}
    for j,k in enumerate('SG'):
        use = (labels==j) & intact & np.isin(ids,keys)
        which = np.searchsorted(keys,ids[use])
        counts = np.bincount(which,minlength=len(keys))
        assert (counts>0).all()
        row = {'n':int(use.sum())}
        for arm in FIELDS:
            per_key = np.bincount(which,weights=values[arm][use],minlength=len(keys))
            row[arm] = float((per_key/counts).mean()) if len(keys) else None
        result[k] = row
    result['mean'] = {arm:.5*(result['S'][arm]+result['G'][arm]) if len(keys) else None
                      for arm in FIELDS}
    return result


def summarize(values,labels,age,post_switch):
    def row(mask):
        return dict(n=int(mask.sum()),**{arm:float(values[arm][mask].mean()) for arm in FIELDS})
    groups = dict(all=np.ones(len(labels),bool),S=labels==0,G=labels==1,
                  early=post_switch & (age<8),later=post_switch & (age>=8))
    for source, group in enumerate('SG'):
        for lo,hi in [(0,1),(1,4),(4,8),(8,16),(16,32),(32,64),(64,128),(128,256)]:
            match = (labels==source) & post_switch & (age>=lo) & (age<hi)
            if match.any():
                groups[f'{group}-{lo}'] = match
    return {k:row(v) for k,v in groups.items()}


def example(h, ids, intact, labels, age, raw, rows, values, loss, train, table, n, kind):
    sel = (ids==h) & intact
    starts = np.flatnonzero(sel)
    key = int(starts[0])
    position = key+8
    history = raw[position-8:position]
    ends = {}
    for src in 'SG':
        x, y = train[src]
        counts = np.bincount(y[x==h],minlength=27)
        ends[src] = {SYMBOLS[i]:int(m) for i,m in enumerate(counts) if m}
    np.testing.assert_allclose(loss[starts],np.broadcast_to(loss[key],(len(starts),2,27)),
                               rtol=0,atol=.0001)
    predictions = {}
    for j,k in enumerate('SG'):
        matches = np.flatnonzero(sel & (labels==j))
        if not len(matches):
            continue
        i = int(matches[0])
        assert raw[i:i+8] == history
        prob = np.exp2(-loss[i])
        w = float(values['prior'][i])
        mixed = (1-w)*prob[0]+w*prob[1]
        actual = rows[i,8]
        assert abs(-np.log2(mixed[actual])-values['Filter'][i])<1e-12
        # Histories are shown with previous evidence only. The target is displayed separately.
        start = max(0,i-31)
        predictions[k] = dict(position=i+8,visit_age=int(age[i]),occurrences=len(matches),
           answer=SYMBOLS[actual],prior=w,trace=values['prior'][start:i+1].tolist(),
           prefix=raw[start+8:i+8].decode(),distribution=mixed.tolist(),
           loss={arm:float(values[arm][i]) for arm in NAMES})
    return dict(group=kind,history=history.decode(),training=ends,observations=predictions,
                model=int(table[int(h)%27**4]//(20000//n)),banks=np.exp2(-loss[key]).tolist())


def examples(classes,ids,intact,labels,age,raw,rows,values,loss,train,table,n):
    selected = []
    for name,count in [('conflict',4),('compatible',2)]:
        seen = set()
        for key in ids[intact & np.isin(ids,classes[name])]:
            if key not in seen:
                selected.append((key,name))
                seen.add(key)
            if len(seen)==count:
                break
    h = 0
    for symbol in ' neighbo':
        h = h*27+SYMBOLS.index(symbol)
    if ((ids==h) & intact).any():
        selected.append((h,'spelling'))
    return [example(h,ids,intact,labels,age,raw,rows,values,loss,train,table,n,kind)
            for h,kind in selected]


def case(probes,table,banks,training,width,first):
    n = len(banks[0])
    raw, hidden = stream(probes,width,first)
    rows = f42.samples(raw)
    loss = forecast(rows[:,:8],table,banks)
    cost = observed(loss,rows[:,8])
    values = predict(cost)
    # The diagnostic using source labels starts only after the online predictions.
    labels = hidden[8:]
    values['Labeled'] = cost[np.arange(len(labels)),labels]
    age = filter25.ages(hidden)[8:]
    intact = age>=8
    post_switch = np.arange(8,len(raw))>=width
    ids = overlap.code(rows,8)
    common = np.intersect1d(ids[intact & (labels==0)],ids[intact & (labels==1)])
    types = histories(training,common)
    result = dict(raw=f42.te.digest(raw),switches=int(np.count_nonzero(age==0)),
                  overall=summarize(values,labels,age,post_switch),matched=len(common),
                  examples=examples(types,ids,intact,labels,age,raw,rows,values,loss,training,table,n),
                  digests={k:f42.te.digest(x.tobytes()) for k,x in values.items()})
    for key, contexts in types.items():
        use = intact & np.isin(ids,contexts)
        order = np.flatnonzero(use)[np.argsort(ids[use])]
        dup = order[:-1][ids[order[:-1]]==ids[order[1:]]]
        same = order[1:][ids[order[:-1]]==ids[order[1:]]]
        assert np.allclose(loss[dup],loss[same],atol=.0001,rtol=0)
        result[key] = context_test(values,ids,labels,intact,contexts)
    return result, cost, values, raw


def decide(arms):
    checks = {}
    for first in 'SG':
        case = arms['20000']['256-'+first]
        r = case['overall']['all']
        c = case['conflict']
        single = min(r['S4'],r['G4'])-r['Filter']
        equal = r['Equal']-r['Filter']
        matched = c['mean']['Equal']-c['mean']['Filter'] if c['histories'] else None
        checks[first] = dict(single=single,equal=equal,matched=matched,
                             coverage=c['histories']>=20,overall=single>=.02 and equal>=.02,
                             conflicts=matched>=.05 if c['histories']>=20 else None)
    return dict(checks=checks,passed=all(x['overall'] and x['conflicts'] for x in checks.values()),
                stop_short=all(x['single']<=0 for x in checks.values()))


def run(args):
    verify = args.action == 'verify'
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(exist_ok=True,parents=True)
    if not verify and any(args.out.iterdir()):
        raise FileExistsError('Choose a new output folder')
    ref, raw_train, probes, table = load(args.source)
    training = training_codes(raw_train)
    report = dict(source=SOURCE, hazard=HAZARD, arms={}, pure={}, bytes={})
    checks = {}
    for n in (20000,200):
        key = str(n)
        banks = checkpoints(args.source,n,ref)
        report['bytes'][key] = dict(pair=sum(b.nbytes for b in banks),dispatch=table.nbytes)
        report['pure'][key] = pure(args.source,n,banks,probes,table,ref['arms'][key])
        print('Pure parity',key,report['pure'][key],flush=True)
        report['arms'][key] = {}
        for width in (256,32):
            if width==32 and report['decision']['stop_short']:
                break
            for first in 'SG':
                name = f'{width}-{first}'
                scores, costs, values, raw = case(probes,table,banks,training,width,first)
                report['arms'][key][name] = scores
                npz = args.out/f'{key}-{name}.npz'
                if verify:
                    with np.load(npz,allow_pickle=False) as file:
                        np.testing.assert_array_equal(file['costs'],costs)
                        np.testing.assert_array_equal(file['prior'],values['prior'])
                    from check_identical_endings import audit
                    checks[key+'-'+name] = audit(raw,probes,raw_train,width,first,banks,table,
                                                  costs,values,scores)
                else:
                    np.savez_compressed(npz,costs=costs,prior=values['prior'])
                print(key,name,scores['overall']['all'],scores['conflict']['mean'],flush=True)
            if n==20000 and width==256:
                report['decision'] = decide(report['arms'])
        del banks
    if verify:
        assert report == json.loads((args.out/'summary.json').read_text())
        (args.out/'audit.json').write_text(json.dumps(checks,indent=2,allow_nan=False)+'\n')
    else:
        f42.te.save_json(args.out,report)
    print(args.action,report['decision'],flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['run','verify','page'])
    cli.add_argument('--source',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args = cli.parse_args()
    if args.action=='page':
        from identical_endings_page import render
        render(args.out)
    else:
        run(args)
