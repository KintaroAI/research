"""F218. Vary the search index while holding four-state reopening fixed."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from crossed_graph import digest, write
import summary_history as old
import summary_query as q
import summary_source as common

SPEC = common.SPECS/'00206-summary-detail.json'
F204 = '60913c180d9ab6be19d3a38064e15da0dfa074619f3aa6f03a3fce5699d7b39e'
VIEWS = ('Root','Child','Raw')
RULES = ('Rise4','Mass4','Past4')
BASE = ('Raw','Ordered','Oracle4','Early4','Last4','Random4')
KNOWN = dict(Raw=94,Ordered=0,Oracle4=92,Early4=10,Last4=0,Random4=1,
             Rise4=16,Mass4=18,Past4=2,Children=64)
DIRECT = tuple(v+r for v in VIEWS for r in RULES)
TRANSFER = tuple(v+'Transfer'+r for v in VIEWS for r in RULES[:2])
ARMS = DIRECT+TRANSFER


def bind(query,history,*paths):
    """Only read historical scores after verifying their archive hashes."""
    assert digest(SPEC.with_suffix('.md'))==q.audit.load(SPEC)['plan_sha256']
    info,models,roots,rows,ids,earlier = q.bind(history,*paths)
    assert digest(query/'scores.json')==digest(query/'verified.json')==F204
    record = q.audit.load(query/'verified.json')
    assert record['setup']==digest(query/'setup.json') and record['decision']=='negative'
    setup = q.audit.load(query/'setup.json')
    assert all(setup[k]==v for k,v in info.items())
    assert record['rows']==json.loads(json.dumps(rows)) and len(rows)==128
    assert set(record['results'])==set(q.ARMS) and len(q.ARMS)==18
    answers,positions = {},{}
    for key,result in record['results'].items():
        path = query/(key+'.npz')
        assert digest(path)==result['rows']
        if key in BASE+RULES:
            with np.load(path) as data:
                answers[key],positions[key] = data['scores'],data['addresses']
            if key in earlier:
                np.testing.assert_allclose(answers[key],earlier[key],rtol=0,atol=1e-6)
    assert digest(query/'signals.npz')==record['signals']
    with np.load(query/'signals.npz') as data:
        signal = data['attention']
    known = q.audit.load(history/'verified.json')['results']['Children']
    assert known['rows']==digest(history/'Children.npz') and known['strict']==64
    with np.load(history/'Children.npz') as data:
        answers['Children'] = data['scores']
    info.update(query=F204,query_driver=info['driver'],query_spec=info['spec_sha256'],
                driver=digest(Path(__file__)),spec_sha256=digest(SPEC),
                auditor=digest(Path(__file__).with_name('audit218.py')),
                prior_auditor=digest(Path(q.__file__).with_name('audit204.py')))
    return info,models,roots,rows,ids,(answers,positions,signal)


def prompt(models,roots,x,layout):
    """Make all three views from one write. Only cutoff and decision time survive."""
    assert all(set(r)=={'cut','target'} for r in layout)
    t = old.positions(layout,'target',x.device)
    future = torch.arange(x.shape[-1],device=x.device)[None,:]>=t[:,None]
    erased = x.masked_fill(future[:,None,None,:],0)
    assert torch.equal(erased[:,:,0],erased[:,:,1])
    h = old.lower(models[0],erased)
    archive = old.earlier(h,layout)
    recent = [v[:,0,r['cut']:r['target']].clone() for v,r in zip(h,layout,strict=True)]
    cuts = [r['cut'] for r in layout]
    assert all(128<=v.size(1)<192 for v in recent) and all(c>=64 and c%64==0 for c in cuts)
    raw = [v[:,:c].clone() for v,c in zip(archive,cuts,strict=True)]
    _,first,_,mu,scale = models
    root,stats = roots['Ordered']
    blocks = torch.cat([v.reshape(-1,64,256) for v in raw])
    child = first.encode(((blocks-mu)/scale).view(-1,8,256)).view(-1,8,256)
    packet = root.encode(q.root.standardize(child,stats))
    assert packet.shape==(2*sum(cuts)//64,256) and packet.dtype==torch.float32
    # Keep the original first-level messages, before any second-level loss.
    estimated = q.decode(models,roots,packet,cuts)
    expanded = first.decoder(child.flatten(0,1))*scale+mu
    restored = [v.reshape(2,c,256) for v,c in
                zip(expanded.flatten(0,1).split([2*c for c in cuts]),cuts,strict=True)]
    assert expanded.isfinite().all() and archive.isfinite().all()
    return dict(Root=estimated,Child=restored,Raw=raw),recent,archive


def layout(rows):
    return [dict(cut=r['cut'],target=r['target']) for r in rows]


def addresses(signal):
    """F204's four-state rules only. No first locations or strings."""
    assert signal.shape[:4]==(2,2,2,8) and 4<=signal.shape[-1]<=65535
    assert np.isfinite(signal).all()
    before,last = signal[:,:,0],signal[:,:,1]
    result = {}
    for name,scores in zip(RULES,(np.maximum(0.,last-before),last,before),strict=True):
        sums = np.lib.stride_tricks.sliding_window_view(scores.sum(2),4,axis=-1).sum(-1)
        result[name] = sums.argmax(-1).astype('<u2')
    return result


def transfer(cuts):
    """Reassign decisions among same-length old memories, preserving the histogram."""
    n = len(cuts)
    assert 2<=n<=65535
    rng = np.random.default_rng(218)
    donor = np.full(n,65535,'<u2')
    groups = []
    cuts = np.asarray(cuts)
    for size in np.unique(cuts):
        ids = rng.permutation(np.flatnonzero(cuts==size))
        assert len(ids)>1
        while len(ids):
            take = len(ids) if len(ids)<=3 else 2
            group,ids = ids[:take],ids[take:]
            donor[group] = np.roll(group,-1)
            groups.append(group.tolist())
    assert np.array_equal(np.sort(donor),np.arange(n))
    assert not np.any(donor==np.arange(n)) and np.array_equal(cuts[donor],cuts)
    return donor,groups


def choose(traces,donor):
    """Transfer the entire 2 by 2 address table before any raw patch or scoring."""
    out = {}
    for view in VIEWS:
        selected = [addresses(a) for a in traces[view]]
        for rule in RULES:
            k = view+rule
            out[k] = np.stack([v[rule] for v in selected])
            if rule!='Past4':
                out[view+'Transfer'+rule] = out[k][donor]
    assert set(out)==set(ARMS)
    return out


def memory(estimate,raw,starts,h,verify=False):
    """The only live answering path. An index never substitutes for a root here."""
    assert len(estimate)==len(raw)==len(starts)==len(h)
    out = h.new_zeros(h.shape)
    for i,(coarse,archive) in enumerate(zip(estimate,raw,strict=True)):
        c = coarse.size(1)
        assert coarse.shape==archive.shape and coarse.size(0)==2
        if not verify:
            out[i,:,:,:c] = coarse[:,None]
        for m,l in np.ndindex(2,2):
            a = int(starts[i,m,l])
            assert 0<=a<=c-4
            patch = archive[m,a:a+4]
            if verify:
                out[i,m,l,:c] = torch.cat((coarse[m,:a],patch,coarse[m,a+4:]))
            else:
                out[i,m,l,a:a+4] = patch
    return out


def fixtures():
    q.fixtures()
    p = np.zeros((2,2,2,8,128))
    p[:,:,:,0,4:8] = .125
    p[:,:,1,5,76:80] = .0625
    for signal in (p,np.roll(p,20,axis=-1),p*0):
        expected = q.addresses(signal)
        for k,a in addresses(signal).items():
            np.testing.assert_array_equal(a,expected[k])
    d,groups = transfer([64,128,64,128,128])
    assert len(groups)==2 and np.all(d!=np.arange(len(d)))


@torch.no_grad()
def admission_checks(models,roots,rows,ids,baseline):
    old.controls()
    fixtures()
    ref,places,original = baseline
    donor,_ = transfer([r['cut'] for r in rows])
    pieces = {k:[] for k in KNOWN}
    errors,root_signals,picks = [],[],[]
    attn = []
    for i in range(0,len(rows),2):
        rows2,x = rows[i:i+2],ids[i:i+2]
        views,recent,archive = prompt(models,roots,x,layout(rows2))
        h = old.lower(models[0],x)
        errors.append(float((archive-old.earlier(h,rows2)).abs().max()))
        for j,r in enumerate(rows2):
            errors.append(float((h[j,:,:,r['cut']:r['target']]-recent[j][:,None]).abs().max()))
            for k in (VIEWS if i==0 else ('Root',)):
                sig,err = q.probabilities(models[0],views[k][j],recent[j],check=i==0)
                if not i:
                    attn.append(err)
                if k=='Root':
                    root_signals.append(sig)
                    picks.append(addresses(sig))
        for key in KNOWN:
            if key=='Children':
                history = q.read(views['Child'],archive,np.zeros((len(x),2,2)),0)
            elif key in RULES:
                pos = np.stack([a[key] for a in picks[-len(x):]])
                history = memory(views['Root'],views['Raw'],pos,h)
            else:
                history = q.get_history(key,views['Root'],archive,places[key][i:i+len(x)])
            z = q.logits(models[0],history,h,rows2)
            assert z.isfinite().all()
            pieces[key].append(old.score(z,x,rows2))
    np.testing.assert_array_equal(np.concatenate(root_signals,-1),original)
    decisions = 0
    for k in RULES:
        pos = np.stack([a[k] for a in picks])
        np.testing.assert_array_equal(pos,places[k])
        decisions += pos.size
    scores = {k:np.concatenate(v) for k,v in pieces.items()}
    held = {k:int(old.crosscheck(v)['strict'].sum()) for k,v in scores.items()}
    gap = max(float(abs(v-ref[k]).max()) for k,v in scores.items())
    assert gap<=1e-6 and max(errors)<=1e-5 and len(attn)==6 and max(attn)<=1e-5
    obs = {('errors','identity'):(0,len(q.ARMS)),('errors','rows'):(0,len(rows)),
           ('max','suffix'):(max(errors),len(rows)),('errors','selectors'):(0,3),
           ('errors','transfer'):(0,len(donor)),('errors','strict'):(0,len(held)),
           ('max','reference'):(gap,sum(v.size for v in scores.values())),
           ('errors','addresses'):(0,decisions),('max','attention'):(max(attn),len(attn))}
    return held,obs


def preflight(models,roots,rows,ids,baseline):
    held,obs = admission_checks(models,roots,rows,ids,baseline)
    assert held==KNOWN
    print('admission',held,obs,flush=True)
    return dict(strict=held,observations=common.observations(SPEC,obs))


def parts(name):
    assert name in ARMS
    source = next(k for k in VIEWS if name.startswith(k))
    rule = next(k for k in RULES if name.endswith(k))
    return source,rule,'Transfer' in name


def cost(name,rows):
    """Standalone mean per prompt and crossing. All memory vectors are FP32."""
    view,rule,transferred = parts(name)
    counts = q.cost(rule,rows)
    c = counts['expanded']
    roots = c/64
    child = 8*roots if view=='Child' else 0
    selection = {'Root':roots,'Child':child,'Raw':c}[view]
    # Root estimates can be reused in the answer. Raw search conservatively
    # charges a second read of the four selected vectors from the archive.
    extra = selection if view!='Root' else 0
    counts['storage_bytes'] += 1024*child
    counts['read_bytes'] += 1024*extra
    counts['decode_projection_macs'] += child*80*256**2
    counts['decode_head_pairs'] += child*4*64
    counts.update(index_bytes=1024*child,selector_read_bytes=1024*selection,
                  extra_read_bytes=1024*extra,selector_positions=c,
                  decoded_messages=9*roots+child,encoded_messages=9*roots,
                  expanded_total=c+child*8,
                  scorer_macs=64*counts['query_rectangle_pairs'],
                  provisional_attention_macs=128*counts['provisional_pairs'],
                  prior_sum_adds=8*15*c,prior_mean_divisions=8*c,
                  rise_subtractions=8*c if rule=='Rise4' else 0,
                  rise_rectifications=8*c if rule=='Rise4' else 0,
                  head_sum_adds=7*c,span_sum_adds=3*(c-3),start_comparisons=c-4,
                  transfer_table_bytes_per_story=2 if transferred else 0)
    return counts


def protocol(rows,width=old.WIDTH):
    """Actual measurement. All views share one write and each table feeds three rules."""
    n = len(rows)
    c = sum(r['cut'] for r in rows)
    blocks = 2*c//64
    lower,upper = 8*n,8*n*len(ARMS)
    shared = cost('RootRise4',rows)
    stages = 4*n*len(VIEWS)
    result = dict(prompts=4*n,stories=n,width=width,lower_sequences=lower,
                  upper_sequences=upper,dense_head_pairs=(lower+upper)*4*width*(width+1),
                  dense_projection_macs=(24*(lower+upper)+upper)*256**2*width,
                  encoded_roots=blocks,encoded_messages=9*blocks,decoded_messages=17*blocks,
                  codec_projection_macs=blocks*(9*65+17*80)*256**2,
                  codec_head_pairs=blocks*(9+17)*4*64,
                  raw_staged_bytes=2*c*1024,decoded_root_staged_bytes=2*c*1024,
                  root_payload_bytes=blocks*1024,child_payload_bytes=8*blocks*1024,
                  exact_reload_bytes=4*n*len(ARMS)*4*1024,
                  signal_tables=stages,ranked_spans=len(DIRECT)*4*(c-3*n),
                  transfer_table_bytes=2*n,address_bytes=2*4*n*len(ARMS),
                  logits_to_cpu_bytes=upper*4*256*4,logits_to_device_bytes=upper*4*256*4,
                  scores_to_cpu_bytes=upper*8,routine_nlogn=False)
    for k in ('query_causal_pairs','query_rectangle_pairs','provisional_pairs',
              'router_projection_macs','cpu_signal_bytes','scorer_macs','provisional_attention_macs'):
        result[k] = round(stages*shared[k])
    return result


def coverage_masks(rows,positions):
    first = np.asarray([r['first'] for r in rows])[:,None,None]
    end = first+np.asarray([len(r['pair'][0].encode()) for r in rows])[:,None,None]
    full = (positions<=first)&(positions+4>=end)
    touch = (positions<end)&(positions+4>first)
    return full,touch


def describe(rows,values,positions,same_rule=None):
    strict = values['strict']
    first = np.asarray([r['first'] for r in rows])
    full = touch = None
    loc = None
    if positions is not None:
        full,touch = coverage_masks(rows,positions)
        loc = q.coverage(rows,positions,4,strict)
        hist = np.bincount(positions.ravel())
        loc.update(first_page=int((positions<64).sum()),start_zero=int((positions==0).sum()),
                   modal_start=int(hist.argmax()),modal_count=int(hist.max()),
                   any_overlap=int(touch.sum()),strict_without_overlap=int((strict&~touch.any((1,2))).sum()),
                   median_distance=float(np.median(abs(positions.astype(int)-first[:,None,None]))),
                   same_as_root=None if same_rule is None else int((positions==same_rule).sum()))
    subsets = {}
    for key,mask in dict(zero=first==0,at48=first==48,other=(first!=0)&(first!=48),late=first>=64).items():
        subsets[key] = dict(n=int(mask.sum()),strict=int(strict[mask].sum()),
                            all_four=None if full is None else int(full[mask].all((1,2)).sum()))
    return dict(old.summary(values),coverage=loc,subsets=subsets)


def decision(values,full,groups):
    """Rate differences, resampling transfer groups to preserve their dependence."""
    n = len(values['Raw']['strict'])
    assert sorted(i for group in groups for i in group)==list(range(n))
    draws = np.random.default_rng(2181).integers(0,len(groups),(5000,len(groups)))
    sizes = np.asarray([len(x) for x in groups])[draws].sum(1)
    def paired(a,b):
        change = a.astype(int)-b.astype(int)
        counts = np.asarray([change[g].sum() for g in groups])
        interval = np.percentile(counts[draws].sum(1)/sizes,[2.5,97.5])
        return dict(gain=float(change.mean()),ci=interval.tolist(),
                    won=int((change>0).sum()),lost=int((change<0).sum()))
    gaps,checks = {},{}
    def contrast(key,alt):
        comp = dict(strict=paired(values[key]['strict'],values[alt]['strict']),
                    covered=paired(full[key],full[alt]))
        gaps[key+'-'+alt] = comp
        return comp
    for rule in RULES[:2]:
        for other in ('RootPast4','RootTransfer'+rule):
            contrast('Root'+rule,other)
        for view in ('Child','Raw'):
            key = view+rule
            features = ['Root'+rule,view+'Past4',view+'Transfer'+rule]
            tests = features+['Early4','Last4','Random4']
            primary = []
            for alt in tests+(['Child'+rule] if view=='Raw' else []):
                item = contrast(key,alt)
                if alt in tests:
                    primary.append(item['strict'])
                if alt in features:
                    primary.append(item['covered'])
            useful = all(v['ci'][0]>0 for v in primary)
            positive = all(v['gain']>0 for v in primary)
            x,base = values[key],values['Oracle4']
            checks[key] = dict(positive=positive,useful=useful,
                count=bool(x['strict'].sum()>=.8*base['strict'].sum()),
                influence=bool(np.median(x['memory'])>=.8*np.median(base['memory'])))
    focus = checks['ChildRise4']
    status = 'success' if focus['useful'] else ('inconclusive' if focus['positive'] else 'negative')
    return dict(decision=status,checks=checks,contrasts=gaps)


def same_answers(positions,arrays):
    """One answering function. Equal locations in the same crossing must be identical."""
    matches = 0
    for i,a in enumerate(ARMS):
        for b in ARMS[:i]:
            ok = positions[a]==positions[b]
            if ok.any():
                np.testing.assert_array_equal(arrays[a][ok],arrays[b][ok])
                matches += int(ok.sum())
    return matches


def stage(models,roots,rows,ids):
    estimates,archive = [],[]
    traces = {k:[] for k in VIEWS}
    for i in range(0,len(rows),2):
        views,recent,_ = prompt(models,roots,ids[i:i+2],layout(rows[i:i+2]))
        for kind in VIEWS:
            for index,local in zip(views[kind],recent,strict=True):
                table,_ = q.probabilities(models[0],index,local)
                traces[kind].append(table)
        estimates.extend(views['Root'])
        archive.extend(views['Raw'])
    return estimates,archive,traces


def answer(src,estimate,archive,positions,rows,ids,verify):
    output = {k:[] for k in ARMS}
    for i in range(0,len(rows),2):
        sl = slice(i,i+2)
        h = old.lower(src,ids[sl])
        for name in ARMS:
            states = memory(estimate[sl],archive[sl],positions[name][sl],h,verify)
            z = q.logits(src,states,h,rows[sl],verify)
            assert z.isfinite().all()
            output[name].append(z.cpu().numpy())
    return {k:np.concatenate(v) for k,v in output.items()}


def evaluate(out,models,roots,rows,ids,baseline,verify):
    ref,prior,signal = baseline
    estimate,archive,traces = stage(models,roots,rows,ids)
    donor,groups = transfer([r['cut'] for r in rows])
    positions = choose(traces,donor)
    arrays = {k:np.concatenate(v,-1) for k,v in traces.items()}
    np.testing.assert_array_equal(arrays['Root'],signal)
    for rule in RULES:
        np.testing.assert_array_equal(positions['Root'+rule],prior[rule])
    saved = common.persist(out/'signals.npz',dict(arrays,donor=donor),verify)
    # All decisions and transfers are now fixed. Only now expose teacher-forced candidates.
    logits = answer(models[0],estimate,archive,positions,rows,ids,verify)
    equal = same_answers(positions,logits)
    values,full,stats,references = {},{},{},{}
    for name in BASE:
        values[name] = old.crosscheck(ref[name])
        pos = None if name in ('Raw','Ordered') else prior[name]
        if pos is not None:
            full[name] = coverage_masks(rows,pos)[0].all((1,2))
        references[name] = describe(rows,values[name],pos)
    for name,z in logits.items():
        p = positions[name]
        scores = old.score(torch.as_tensor(z,device=ids.device),ids,rows)
        np.testing.assert_allclose(scores,old.reference_scores(torch.from_numpy(z),rows),atol=1e-6,rtol=0)
        view,rule,transferred = parts(name)
        if view=='Root' and not transferred:
            np.testing.assert_allclose(scores,ref[rule],rtol=0,atol=1e-6)
        data = common.persist(out/(name+'.npz'),dict(logits=z,scores=scores,addresses=p),verify)
        values[name] = old.crosscheck(scores)
        full[name] = coverage_masks(rows,p)[0].all((1,2))
        info = describe(rows,values[name],p,positions['Root'+rule])
        stats[name] = dict(info,rows=data,cost=cost(name,rows))
        print(name,info['strict'],info['coverage']['all_four'],info['memory']['median'],flush=True)
    return dict(rows=rows,signals=saved,results=stats,references=references,
                protocol=protocol(rows,ids.size(-1)),groups=groups,equal_answers=equal,
                **decision(values,full,groups))


@torch.no_grad()
def main(mode,out,cache,archive,prior,recipient,phrases,fixture,reference,recursive,history,query):
    start = time.monotonic()
    info,models,roots,rows,ids,baseline = bind(query,history,cache,archive,prior,recipient,
                                               phrases,fixture,reference,recursive)
    out.mkdir(exist_ok=True,parents=True)
    gate = out/'setup.json'
    if mode=='preflight':
        write(gate,dict(info,**preflight(models,roots,rows,ids,baseline)))
        return
    verify = mode=='verify'
    setup = q.audit.load(gate)
    assert mode in ('run','verify') and all(setup[k]==v for k,v in info.items())
    assert setup['strict']==KNOWN
    rules = q.audit.load(SPEC)
    gates = rules['input']+rules['control']+rules['measurement']
    for obs,check in zip(setup['observations'],gates,strict=True):
        assert (obs['group'],obs['metric'])==(check['group'],check['metric'])
        assert obs['count']>=check['min_count'] and np.isfinite(obs['value'])
        assert {'==':obs['value']==check['limit'],'<=':obs['value']<=check['limit']}[check['op']]
    obj = evaluate(out,models,roots,rows,ids,baseline,verify)
    common.done(out,dict(setup=digest(gate),**obj),verify)
    print('ChildRise4',obj['checks']['ChildRise4'],'seconds',round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
