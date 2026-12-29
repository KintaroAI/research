"""F162. Read tiny stories with a fixed budget of exact older positions."""
from pathlib import Path
from statistics import median
import math
import sys
import time

import numpy as np
import torch

import check_story_name as audit
from crossed_graph import digest, write
import landmark_reference as reference
import landmarks
import normalized_name as archive
import story_depth as base
import story_name as probe
from story_normalized import normalized

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00150-name-landmarks.json'
ARMS = ('Full', 'Local', 'Random', 'Capitals')
SEEDS = ('Dense-1461','Dense-1462')
N = 128
read = probe.read


def inputs(cache, short, names):
    archive.validate(short)
    assert '3090' in torch.cuda.get_device_name() and torch.cuda.device_count() == 1
    assert torch.get_float32_matmul_precision() == 'highest'
    assert read(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    info, old = read(names/'setup.json'), read(names/'verified.json')
    assert info['spec_sha256'] == digest(archive.SPEC)
    assert all(digest(HERE/(k+'.py')) == v for k,v in info['code'].items())
    assert old['setup'] == digest(names/'setup.json') and not old['failed']
    assert old['verifier'] == digest(HERE/'check_story_name.py')
    assert old['scores_sha'] == digest(names/'scores.json')
    assert old['rows'] == info['rows'] and old['prior'] == info['prior'] == digest(short/'verified.json')
    fits = probe.evidence(short)
    weights = {}
    for label in SEEDS:
        sha = digest(short/(label+'-final.pt'))
        assert sha == fits['fits'][label]['final']['checkpoint_sha'] == old['fits'][label]['checkpoint']
        assert sha == info['fits'][label]['checkpoint']
        weights[label] = sha
    val = fits['corpus']['validation']
    assert digest(cache/'validation.bin') == val['sha'] and val['nbytes'] == 524289
    assert digest(probe.BASE/'data01.json') == old['selection']['data01']
    rows, pilot = info['rows'], info['pilot']
    ids = probe.expand(rows + pilot, read(probe.BASE/'data01.json'))
    assert ids.shape == (544,2,2,2048) and probe.fingerprint(ids.numpy()) == info['inputs']
    assert len({r['doc'] for r in rows+pilot}) == 544 and len(pilot) == 32
    assert [r['group'] for r in rows] == list(np.repeat(np.arange(4), N))
    ident = dict(spec_sha256=digest(SPEC), names=digest(names/'verified.json'), weights=weights,
                 inputs=info['inputs'], validation=val, torch=torch.__version__,
                 gpu=torch.cuda.get_device_name(), uuid=str(torch.cuda.get_device_properties(0).uuid),
                 code={k:digest(HERE/(k+'.py')) for k in ('landmarks','landmark_reference','name_landmarks')})
    return ident, rows, pilot, ids, old, fits


def mask_checks(ids, rows):
    """Independent ranks, counts, equivalence and direct first-name coverage."""
    tokens = ids.flatten(0,2).long()
    coverage = {}
    for arm in ARMS:
        if arm == 'Full':
            coverage[arm] = [True]*len(rows)
            continue
        selected = landmarks.select(tokens.cuda(), arm).cpu()
        oracle = reference.select(tokens, arm)
        assert selected.shape == (len(tokens),16,4,16) and torch.equal(selected, oracle)
        by_case = selected.reshape(len(rows),4,16,-1)
        assert torch.equal(by_case, by_case[:,:1].expand_as(by_case))
        covered = []
        for i,row in enumerate(rows):
            block = (row['target']-1)//128
            allowed = set(by_case[i,0,block].tolist())
            allowed.update(range(max(0,128*(block-1)), row['target']))
            name = range(row['first'], row['first']+len(row['pair'][0]))
            covered.append(all(j in allowed for j in name))
        coverage[arm] = covered
    assert not any(coverage['Local'][384:512])
    return coverage


def qualified(info):
    spec = read(SPEC)
    rules = spec['input']+spec['control']+spec['measurement']
    metrics = {(i['metric'],i['group']):i for i in info['observations']}
    assert len(rules) == len(metrics) == len(info['observations'])
    for rule in rules:
        item = metrics[rule['metric'],rule['group']]
        x, y = item['value'],rule['limit']
        assert math.isfinite(x) and item['count'] >= rule['min_count']
        assert {'==':x==y,'>=':x>=y,'<=':x<=y,'<':x<y}[rule['op']],item
    assert info['seconds'] < 600


def stats(scores, rows):
    return [probe.measures(scores[j:j+N], rows[j:j+N])[0] for j in range(0,4*N,N)]


def reader(model, arm):
    def call(x, erase=False):
        assert not erase
        return landmarks.forward(model, x, arm)
    return call


def setup(out, cache, short, names):
    start = time.monotonic()
    assert not (out/'setup.json').exists()
    info, rows, pilot, ids, old, fits = inputs(cache, short, names)
    checks = []
    def add(metric,group,value,count):
        checks.append(dict(metric=metric,group=group,value=value,count=count))
    add('errors','paired bytes',0,544)
    add('mismatch','models',0,2)
    coverage = mask_checks(ids, rows+pilot)
    add('mismatch','selected keys',0,544*4*3)
    copy, wrong, prior = probe.controls(rows+pilot)
    assert copy['both']==544 and wrong['accuracy']==prior['both']==0 and prior['accuracy']==.5
    add('errors','synthetic scorer',0,544)
    old_counts = {k:[r['both'] for r in stats(np.array(old['fits'][k]['scores']),rows)] for k in SEEDS}
    add('both correct','archived full',min(r[2] for r in old_counts.values()),2)
    validation = base.rows(cache, 'validation')
    hits, bad, err = base.check_scorer(validation)
    assert err < 1e-6 and validation.shape == (256,2049)
    add('mismatches','validation scorer',524288-hits+bad,524288)
    # Real sequence disjoint from paired cases, exercising every range.
    text = validation[0:1,:-1].cpu().long()
    pilots = {}
    for label in SEEDS:
        model = probe.reader(short, fits, label).eval().double()
        assert all(len(layer.qkv._forward_hooks)==1 for layer in model.layers)
        errors = {}
        for arm in ARMS:
            z = reference.forward(model,text,arm)
            y = landmarks.forward(model,text,arm)
            assert z.dtype == y.dtype == torch.float64 and z.shape == y.shape == (1,2048,256)
            errors[arm] = (z-y).abs().max().item()
            assert math.isfinite(errors[arm])
        model.float().cuda()
        for arm in ARMS:
            f = reader(model,arm)
            scores = probe.score(f,pilot,ids[-32:])
            near = probe.measures(scores,pilot)[0]
            future = probe.future_error(f,pilot[:2],ids[-32:-30])
            independent = audit.log_scores(f,pilot,ids[-32:].numpy(),False,'cuda')
            np.testing.assert_allclose(independent,scores,rtol=0,atol=1e-8)
            pilots[label+' '+arm] = dict(both=near['both'],future=future,fp64=errors[arm])
            print(label,arm,pilots[label+' '+arm],flush=True)
    add('both correct','near pilot',min(r['both'] for r in pilots.values()),8)
    add('logit change','future edits',max(r['future'] for r in pilots.values()),8)
    add('max error','explicit FP64',max(r['fp64'] for r in pilots.values()),8)
    info.update(observations=checks,pilot=pilots,full=old_counts,coverage=coverage,
                seconds=time.monotonic()-start)
    write(out/'setup.json',info)
    print(checks)
    qualified(info)


def validate(model, data):
    ticks, blocks, hits = [], [], []
    batches = list(data.long().split(8))
    for batch in batches[:4]:
        model(batch[:,:-1])
    for batch in batches:
        x = batch[:,:-1]
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        z = model(x)
        torch.cuda.synchronize()
        ticks.append(time.perf_counter_ns()-start)
        values, correct = base.score(z,batch[:,1:])
        blocks.extend(values.mean(dim=1).tolist())
        hits.extend(correct.sum(dim=1).tolist())
    return dict(ns=ticks, losses=blocks, hits=hits)


def run(out, cache, short, names):
    start = time.monotonic()
    assert not (out/'scores.json').exists()
    info = read(out/'setup.json')
    qualified(info)
    ident, rows, _, ids, _, fits = inputs(cache, short, names)
    assert all(info[k]==v for k,v in ident.items())
    validation = base.rows(cache,'validation')
    result = {}
    for label, arms in zip(SEEDS,(ARMS,ARMS[::-1])):
        model = probe.reader(short,fits,label).eval().cuda()
        result[label] = {}
        for arm in arms:
            f = reader(model,arm)
            valid = validate(f,validation)
            scores = probe.score(f,rows,ids[:512])
            assert np.isfinite(scores).all()
            measures = stats(scores, rows)
            counts = [v['both'] for v in measures]
            if arm == 'Full':
                assert counts == info['full'][label] and counts[2] >= 96
            if arm == 'Local':
                np.testing.assert_array_equal(scores[384:,0],scores[384:,1])
            result[label][arm] = dict(validation=valid,scores=scores.tolist(),stats=measures)
            print(label,arm,counts,'validation',np.mean(valid['losses']),'seconds',time.monotonic()-start)
            assert time.monotonic()-start+info['seconds'] <= 600
    write(out/'scores.json',dict(fits=result,setup=digest(out/'setup.json'),seconds=time.monotonic()-start))


def compare(masks, draws, j):
    data = {k:v['stats'][j]['both'] for k,v in masks.items()}
    gap = masks['Capitals']['both'][j].astype(float)-masks['Random']['both'][j]
    gain = float(gap.mean())
    lo, hi = np.quantile(gap[draws].mean(1),[.025,.975])
    retained = data['Capitals']/data['Full'] if data['Full'] else None
    ok = gain >= .10 and lo > 0 and retained is not None and retained >= .75 and data['Capitals'] > data['Local']
    return dict(counts=data,gain=gain,ci95=[float(lo),float(hi)],retained=retained,passed=bool(ok))


def verify(out, cache, short, names):
    info, scores = read(out/'setup.json'), read(out/'scores.json')
    qualified(info)
    assert scores['setup'] == digest(out/'setup.json') and set(scores['fits']) == set(SEEDS)
    ident, rows, pilot, ids, old, fits = inputs(cache, short, names)
    assert all(info[k]==v for k,v in ident.items())
    assert 0 < scores['seconds'] <= 600-info['seconds']
    assert mask_checks(ids, rows+pilot) == info['coverage']
    groups = [slice(j,j+N) for j in range(0,512,N)]
    coverage = {a:[sum(v[s]) for s in groups] for a,v in info['coverage'].items()}
    draws = np.random.default_rng(162).integers(0,N,size=(5000,N))
    pairs, final = {}, {}
    for label in SEEDS:
        masks = final[label] = {}
        model = probe.reader(short,fits,label).eval().cuda()
        assert set(scores['fits'][label]) == set(ARMS)
        for arm in ARMS:
            entry = scores['fits'][label][arm]
            observed = np.asarray(entry['scores'])
            # Recompute with the independent, pre-byte log-sum-exp scorer.
            raw = audit.log_scores(reader(model,arm),rows,ids[:512].numpy(),False,'cuda')
            np.testing.assert_allclose(raw,observed,atol=1e-8,rtol=0)
            values = [audit.outcomes(raw[s],rows[s]) for s in groups]
            metrics = [audit.summary(v) for v in values]
            for previous, now in zip(entry['stats'],metrics,strict=True):
                audit.compare_stats(previous,now)
            if arm == 'Full':
                counts = [m['both'] for m in metrics]
                assert counts == info['full'][label] and counts[2] >= 96
                assert counts == [m['both'] for m in old['fits'][label]['stats']]
            if arm == 'Local':
                np.testing.assert_array_equal(raw[384:,0],raw[384:,1])
            timing = entry['validation']
            assert len(timing['ns']) == 32 and all(isinstance(i,int) and i>0 for i in timing['ns'])
            assert len(timing['losses']) == len(timing['hits']) == 256
            assert all(0 < i < math.inf for i in timing['losses'])
            assert all(0 <= i <= 2048 for i in timing['hits'])
            bpb = sum(timing['losses'])/256
            masks[arm] = dict(stats=metrics,both=[v['both'] for v in values],
                              median_ms=median(timing['ns'])/1e6,bpb=bpb,
                              accuracy=sum(timing['hits'])/524288)
        pairs[label] = [compare(masks,draws,j) for j in range(4)]
        print(label,pairs[label][2:],flush=True)
        for arm,m in masks.items():
            del m['both']
            m['cost'] = m['bpb']-masks['Full']['bpb']
            m['loss_flag'] = m['cost'] > .05
    ok = [p[2]['passed'] for p in pairs.values()]
    verdict = 'pass' if all(ok) else 'mixed' if any(ok) else 'miss'
    result = dict(**ident,setup=scores['setup'],scores_sha=digest(out/'scores.json'),fits=final,
                  pairs=pairs,coverage=coverage,verdict=verdict,groups=list(probe.GROUPS),
                  seconds=scores['seconds']+info['seconds'])
    write(out/'verified.json',result)
    print('Verdict',verdict,'coverage',coverage)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Require Python assertions')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out, cache, short, names = map(Path,sys.argv[2:])
    out.mkdir(exist_ok=True,parents=True)
    with torch.inference_mode(), normalized(capacity=2048):
        dict(setup=setup,run=run,verify=verify)[sys.argv[1]](out,cache,short,names)
