"""F241. Reopen last-layer paths before and after Recent training, with no updates here."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

import audit236
import audit241
from crossed_graph import digest, write
import path_fidelity as fidelity
import recent_tune as recent

tune = recent.previous
search, frozen = fidelity.search, recent.frozen
scatter, shift = recent.scatter, recent.shift
SPEC = frozen.HERE.parent/'tasks/00229-path-adapt.json'
SEEDS, GAPS = scatter.SEEDS, scatter.GAPS
STEPS = ('0','5000')
ARMS = ('Base','Key4','Shift4','Key16','Full')
NATIVE = {'Base':'Recent','Full':'FullLast'}
F238 = '06eddb176d193882261271a7b7cc5735bea9a743089ad2e57f468d42e4bf60f7'
F239 = 'b715c59bec8628a13e099ccc13c111268a4c9a7607311f38e05d4f1739ae1efc'


def bind(cache,archive,late,placement,fresh,dense,paths,adapted,offset):
    """Reconstruct the two open probes without touching training data."""
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    assert digest(archive/'verified.json')==scatter.F157
    a,_ = tune.source(late,tune.F217)
    b,_ = tune.source(placement,tune.F227)
    c,_ = tune.source(fresh,tune.F228)
    d,control = tune.source(dense,recent.F231)
    e,prior = tune.source(paths,fidelity.F236)
    f,learned = tune.source(adapted,F238)
    g,_ = tune.source(offset,F239)
    assert f['continuation']==recent.F231 and g['paths']==fidelity.F236
    assert a['stream']==b['stream']==d['shift']==f['shift']
    assert c['stream']==d['scatter']==f['scatter']==e['stream']
    code = {}
    for old in (a,b,c,d,e,f,g):
        assert old['code']==frozen.sources(*old['code'])
        assert old['torch']==str(torch.__version__)
        code.update(old['code'])
    code.update(frozen.sources('path_adapt','audit241'))
    assert shift.admitted(frozen.load(recent.SPEC),f['observations'])
    assert shift.admitted(frozen.load(fidelity.SPEC),g['observations'])
    report = frozen.inputs(cache,archive,'report')
    probes = dict(shift=tune.shifted(a,report),scatter=scatter.fixtures(fresh,cache))
    p = c['pilot']
    ids = scatter.pack(p,report.tobytes(),c['selection']['shards'])
    assert sha256(ids.numpy()).hexdigest()==c['pilot_stream']
    all_rows = [r for rows,_ in probes.values() for r in rows]+p
    assert len({r['doc'] for r in all_rows})==len({r['template'] for r in all_rows})==520
    for rows,x in probes.values():
        assert x.shape==(256,2,2,8192) and [r['group'] for r in rows]==[2]*128+[3]*128
    assert len(p)==8
    learned_sha = {}
    for s in SEEDS:
        key=s+'-Recent'
        fit = adapted/(key+'.json')
        assert learned['fits'][key]==digest(fit)
        learned_sha[s] = frozen.load(fit)['states']['5000']
        assert digest(adapted/(key+'-5000.pt'))==learned_sha[s]
    assert d['weights']==f['weights']==c['weights']
    meta = dict(spec_sha256=digest(SPEC),code=code,gpu=f['gpu'],torch=f['torch'],initial=f['weights'],
                fits=learned['fits'],terminal=learned_sha,shift=a['stream'],scatter=c['stream'],
                pilot_stream=c['pilot_stream'],pages=[r['page'] for r in probes['scatter'][0]],
                references=[scatter.F157,tune.F217,tune.F227,tune.F228,recent.F231,fidelity.F236,F238,F239])
    return meta,probes,(p,ids),control['results'],learned['results'],prior['results']


def load_model(archive,adapted,s,step):
    model = frozen.frozen(archive,int(s))
    if step=='5000':
        model.load_state_dict(torch.load(adapted/(s+'-Recent-5000.pt'),weights_only=True,map_location='cpu'))
    assert not model.training and not any(x.requires_grad for x in model.parameters())
    return recent.install(model,'Recent')


def forward(model,tokens,batch,positions,*,stats=None,checks=None):
    """All readers share last-layer states. No earlier location or label is passed to a reader."""
    bank,x,z = search.setup_bank(model,tokens,batch,positions)
    outputs = {}
    for arm in ARMS:
        y,a,l = fidelity.shifted4(bank) if arm=='Shift4' else bank.read(arm)
        outputs[arm] = search.path.logits(model,x,y)
        if stats is not None:
            # F236's older Shift is a 32-path policy. Count Shift4 at its actual width.
            hints,totals = stats
            metrics,splits,_ = search.metrics(bank,a,l,hints,'Key4' if arm=='Shift4' else arm)
            if arm=='Key4':
                key_counts = splits
            if arm=='Shift4':
                assert torch.equal(key_counts,splits)
                if checks is not None:
                    checks['cost'].extend([0]*splits.numel())
            for k,v in metrics.items():
                totals[arm][k]+=v
        if checks is not None:
            # First presentation and first query of each pilot. Every head is checked.
            for j in (0,batch.index(4)):
                sl = slice(4*j,4*j+4)
                direct = audit236.direct(z[batch[j]].cpu().numpy(),positions[j],
                                         a[sl].cpu().numpy(),l[sl].cpu().numpy())
                checks['row'].append(float(np.max(abs(y[j].cpu().numpy()-direct))))
    return outputs


def edit_checks(model,tokens,batch,positions,labels,logits,checks):
    """Erase the unknown suffix separately for each answer byte and score original labels."""
    b = torch.tensor(batch,device=tokens.device)
    q = torch.tensor(positions,device=tokens.device)
    first = torch.tensor([positions[batch.index(i)] for i in range(8)],device=tokens.device)
    offset = q-first[b]
    indexes = torch.arange(tokens.shape[1],device=tokens.device)
    masked = {a:torch.empty_like(z) for a,z in logits.items()}
    for j in range(int(offset.max())+1):
        changed = tokens.masked_fill(indexes[None,:]>first[:,None]+j,0)
        out = forward(model,changed,batch,positions)
        keep = offset==j
        for a,z in out.items():
            masked[a][keep] = z[keep]
    original = tokens.clone()
    old = original[torch.arange(8,device=tokens.device),first]
    original[torch.arange(8,device=tokens.device),first] = (old+73)%256
    visible = forward(model,original,batch,positions)
    for a,z in logits.items():
        full = search.reduce_scores(z,labels,batch,2,False)
        cut = search.reduce_scores(masked[a],labels,batch,2,True)
        checks['masked'].extend(abs(full-cut).ravel())
        diff=(visible[a]-z).abs().amax(-1)
        checks['visible'].extend(diff[offset==0].tolist())


def evaluate(model,rows,ids,replay=False,checks=None):
    assert len(rows)==len(ids) and len(rows)%2==0
    raw = defaultdict(list)
    costs = {a:defaultdict(int) for a in ARMS}
    for i in range(0,len(rows),2):
        tokens = ids[i:i+2].flatten(0,2).long().cuda()
        batch,positions,hints,_ = search.requests(rows[i:i+2])
        labels = tokens[batch,np.asarray(positions)+1]
        logits = forward(model,tokens,batch,positions,stats=(hints,costs),checks=checks)
        if checks is not None:
            edit_checks(model,tokens,batch,positions,labels,logits,checks)
        for a,z in logits.items():
            values = search.reduce_scores(z,labels,batch,2,replay)
            assert np.isfinite(values).all()
            raw[a].append(values)
    for k in ('dots','splits','padded','live','queries','heads'):
        assert costs['Key4'][k]==costs['Shift4'][k]
    return {a:np.concatenate(values) for a,values in raw.items()},costs


def draw(pages):
    rng = np.random.default_rng(241)
    if pages is None:
        return rng.integers(0,128,(5000,128))
    assert sorted(pages)==list(np.repeat(np.arange(16,48),4))
    order = np.argsort(pages,kind='stable').reshape(32,4)
    return order[np.arange(32)[None,:,None],rng.integers(0,4,(5000,32,4))].reshape(5000,128)


def wins(raw):
    return search.window.src.pairs(raw)


def estimate(delta,ix):
    return float(delta.mean()),np.percentile(delta[ix].mean(1),[2.5,97.5]).tolist()


def compare(a,b,ix):
    stats = shift.paired(a,b,ix)
    stats['cost'],stats['cost_ci'] = estimate(scatter.costs(a)-scatter.costs(b),ix)
    return stats


def enough(value,dense):
    return 5*value['both']>=4*max(dense) and value['median']>0


def gain_ok(pair):
    return pair['gain']>=.05 and pair['ci'][0]>0 and pair['cost']<0


def safe(pair):
    return pair['gain']>-.05


def synthetic():
    ok = dict(gain=.05,ci=[.001,.1],cost=-.001)
    sample = np.array([[[1,0],[0,1]],[[1,1],[0,1]],[[0,1],[1,0]]])
    return [wins(sample).tolist()==[1,0,0], gain_ok(ok), not gain_ok(dict(ok,ci=[0,.1])),
            not gain_ok(dict(ok,cost=0)),safe(dict(gain=-6/128)),not safe(dict(gain=-7/128)),
            not enough(dict(both=80,median=2),[100,101]),
            enough(dict(both=81,median=2),[101,100]),not enough(dict(both=81,median=0),[101,100])]


def preflight(archive,adapted,pilots,controls):
    checks = defaultdict(list)
    checks['prompts'] = [0]*2080
    checks['decision'] = [int(not v) for v in synthetic()]
    for s in SEEDS:
        for step in STEPS:
            for p in tune.PROBES:
                for gap in GAPS:
                    r = controls[s][step]['Dense'][p][gap]
                    checks['dense'].append(r['both'])
                    checks['influence'].append(r['median'])
            model = load_model(archive,adapted,s,step)
            raw,_ = evaluate(model,*pilots,checks=checks)
            for a,native in NATIVE.items():
                truth = scatter.score(recent.install(model,native),*pilots,independent=True)
                checks[a.lower()].extend(abs(raw[a]-truth).ravel())
            print('pilot',s,step,max(checks['masked']),max(checks['row']),flush=True)
            del model
    return shift.observations(frozen.load(SPEC),checks)


def analyze(records,controls,prior,pages):
    tests,details = {},{}
    for p in tune.PROBES:
        for gap,sl in GAPS.items():
            key = p+'-'+gap
            dense = [controls[k]['Dense'][p][gap]['both'] for k in STEPS]
            sample = draw(pages[sl] if p=='scatter' else None)
            items,change = {},[]
            for step in STEPS:
                data = records[step]
                raw = {a:np.array(row[p]['scores'])[sl] for a,row in data.items()}
                edges = [(a,'Base') for a in ARMS if a!='Base']+[('Key4',a) for a in ('Shift4','Key16','Full')]
                pairs = {a+'-'+b:compare(raw[a],raw[b],sample) for a,b in edges}
                change.append(wins(raw['Key4'])-wins(raw['Base']))
                items[step] = dict(vs=pairs,dense_ok=enough(data['Key4'][p][gap],dense))
            after = items['5000']
            tests[key] = after['dense_ok']
            if gap=='medium':
                tests[key+'-safe'] = safe(after['vs']['Key4-Base'])
            if key=='scatter-far':
                for base in ('Base','Shift4'):
                    tests['gain-'+base] = gain_ok(after['vs']['Key4-'+base])
            mean,bounds = estimate(change[1]-change[0],sample)
            details[key] = dict(dense=dense,points=items,change=mean,ci=bounds)
    earlier = {a:r['both'] for a,r in prior.items() if a in ARMS}
    return dict(cells=details,tests=tests,f236=earlier,passed=all(tests.values()))


def evaluate_start(s,archive,adapted,probes,native,saved):
    records = {}
    for step in STEPS:
        model = load_model(archive,adapted,s,step)
        data = records[step] = {a:{} for a in ARMS}
        for p,(rows,ids) in probes.items():
            raw,cost = evaluate(model,rows,ids,replay=saved is not None)
            for arm,x in raw.items():
                if arm in NATIVE:
                    full = np.asarray(native[step][NATIVE[arm]][p]['scores'])
                    np.testing.assert_allclose(x,full,rtol=0,atol=.001)
                    np.testing.assert_array_equal(wins(x),wins(full))
                if saved is not None:
                    prior = saved[step][arm][p]
                    assert cost[arm]==prior['cost']
                    np.testing.assert_allclose(x,prior['scores'],rtol=0,atol=1e-6)
                    x = np.asarray(prior['scores'])
                row = data[arm][p] = dict(scores=x.tolist(),cost=dict(cost[arm]))
                for gap,sl in GAPS.items():
                    row[gap] = scatter.group(rows[sl],x[sl])
                print(s,step,p,arm,row['medium']['both'],row['far']['both'],flush=True)
        del model
    return records


@torch.inference_mode()
def main(mode,out,cache,archive,late,placement,fresh,dense,paths,adapted,offset):
    assert __debug__ and mode in ('preflight','run','verify')
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    info,probes,pilots,controls,reference,prior = bind(
        cache,archive,late,placement,fresh,dense,paths,adapted,offset)
    assert torch.cuda.get_device_name()==info['gpu']=='NVIDIA GeForce RTX 4090'
    assert torch.get_float32_matmul_precision()=='highest'
    path = out/'setup.json'
    spec = frozen.load(SPEC)
    if mode=='preflight':
        obs = preflight(archive,adapted,pilots,controls)
        print('Setup',obs,flush=True)
        assert shift.admitted(spec,obs)
        write(path,dict(**info,observations=obs))
        return
    setup = frozen.load(path)
    assert all(setup[k]==v for k,v in info.items()) and shift.admitted(spec,setup['observations'])
    replay = mode=='verify'
    saved = frozen.load(out/'scores.json') if replay else None
    results,starts = {},{}
    for s in SEEDS:
        results[s] = evaluate_start(s,archive,adapted,probes,reference[s],
                                    saved['results'][s] if replay else None)
        starts[s] = analyze(results[s],controls[s],prior[s],info['pages'])
        print('Checks',s,starts[s]['tests'],flush=True)
    decision = 'success' if all(r['passed'] for r in starts.values()) else 'negative'
    final = dict(setup=digest(path),results=results,starts=starts,decision=decision)
    if replay:
        assert final==saved
    write(out/('verified.json' if replay else 'scores.json'),final)
    print(mode,decision,flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
