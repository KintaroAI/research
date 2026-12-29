"""F170. Generalization to unseen spellings under ordinary causal attention."""
from hashlib import sha256
from pathlib import Path
import sys
import time

import numpy as np
import torch

import channel_budget
import channel_groups
import channel_model
import channel_names as names
import channel_transfer_inputs as selection
import check_story_name as audit
from crossed_graph import digest, write
from normalized_cost import device

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00158-channel-transfer.json'
SEEDS = (1461, 1462)
CASES = (64, 89, 72)
N = sum(CASES)
FAMILIAR = ['Lily', 'Lucy']
read = names.read


def sources(paths):
    out, cache, full, compact, familiar, groups = paths
    assert read(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    for root in (full, compact, familiar, groups):
        assert read(root/'verified.json')['setup'] == digest(root/'setup.json')
    previous = read(familiar/'setup.json')
    latest = read(groups/'verified.json')
    assert previous['inputs'] == digest(familiar/'inputs.json')
    assert previous['full'] == latest['prior'] == digest(full/'verified.json')
    assert previous['compact'] == latest['budget'] == digest(compact/'verified.json')
    assert previous['driver'] == digest(Path(names.__file__))
    assert latest['verifier'] == digest(HERE/'check_channel_groups.py')
    for mod in ('channel_model', 'crossed', 'story_normalized'):
        assert digest(HERE/(mod+'.py')) == read(full/'setup.json')['source'][mod]
    assert digest(Path(channel_budget.__file__)) == read(compact/'verified.json')['source']
    assert read(groups/'setup.json')['source'] == digest(Path(channel_groups.__file__))
    return dict(spec_sha256=digest(SPEC), driver=digest(Path(__file__)),
                selector=digest(Path(selection.__file__)), torch=torch.__version__,
                familiar=digest(familiar/'verified.json'), groups=digest(groups/'verified.json'),
                code={n:digest(HERE/(n+'.py')) for n in ('story_name', 'check_story_name', 'channel_names')})


def records(paths):
    out, cache, full, compact, familiar, groups = paths
    prior = read(familiar/'verified.json')['widths']['2048']
    assert prior['verification'] == digest(familiar/'verified-2048.json')
    assert read(familiar/'verified-2048.json')['raw'] == digest(familiar/'scores-2048.json')
    saved = read(familiar/'scores-2048.json')['fits']
    for label, row in names.records(full, compact, 2048):
        if row[1] in (2048, 512):
            assert prior['fits'][label]['sha'] == saved[label]['sha'] == row[-1]
            assert prior['fits'][label]['raw'] == saved[label]['raw']
            yield label, row
    signed = read(groups/'verified.json')
    wide = signed['widths']['2048']
    root = groups/'2048'
    assert wide['verified'] == digest(root/'verified.json') and wide['device'] == prior['device']
    checked = read(root/'verified.json')
    assert checked['device'] == prior['device'] and checked['setup'] == signed['setup']
    for arm in ('Cycle256', 'Layer256'):
        for seed in SEEDS:
            key = f'{arm}-{seed}'
            path = root/(key+'.json')
            fit, meta, check = wide['fits'][key], read(path), checked['fits'][key]
            assert digest(path) == fit['record'] == check['record']
            assert meta['checkpoint'] == fit['checkpoint'] == check['checkpoint']
            assert meta['setup'] == signed['setup'] and meta['device'] == prior['device']
            assert (meta['arm'], meta['width'], meta['seed']) == (arm, 2048, seed)
            assert meta['status'] == 'complete' and meta['step'] == 20000 and fit['finite']
            yield f'{arm}x2048-{seed}', (arm, 2048, path.with_suffix('.pt'), fit['checkpoint'])


def readers(paths):
    for label, (arm, width, path, fingerprint) in records(paths):
        assert digest(path) == fingerprint
        if width == 512:
            model = channel_budget.Dense(512)
        elif arm in channel_groups.ARMS:
            model = channel_groups.Reader(arm, width)
        else:
            model = channel_model.Reader(arm, width)
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        yield label, model.eval().cuda(), fingerprint
        del model


def data(paths, independent):
    out, cache, full, compact, familiar, groups = paths
    rows, novel, ids, info = selection.prepare(cache, full, familiar, independent=independent)
    source = [row['source'] for row in rows]
    assert len(rows) == len(set(source)) == N and set(ids) == set(range(16))
    original = read(familiar/'inputs.json')
    assert digest(familiar/'inputs.npy') == original['ids']
    base = [original['rows'][i] for i in source]
    assert all(r['pair'] == FAMILIAR for r in base)
    assert source == [i for i,r in enumerate(original['rows'][:-32]) if r['pair'] == FAMILIAR]
    assert [r['group'] for r in rows] == [g for g,n in enumerate(CASES) for _ in range(n)]
    x = np.load(familiar/'inputs.npy', allow_pickle=False)
    if independent:
        x = audit.contexts(original['rows'], read(audit.DATA/'data01.json'))[:,:,:,:512].copy()
    assert sha256(x).hexdigest() == original['sha'] and novel.shape == (N,2,2,512)
    return dict(rows=rows, pair_ids=ids, info=info, sha=sha256(novel.tobytes()).hexdigest()), (
        (base, x[source]), (rows, novel), (original['rows'][-32:], x[-32:]))


def observations(info):
    pilots = info['pilots']
    tests = info['controls']
    near = [pilots[f'Dense2048-{seed}']['stats']['accuracy'] for seed in SEEDS]
    def metric(key, group, value, count):
        return dict(metric=key, group=group, value=value, count=count)
    return [metric('errors','cases',info['data']['info']['errors'],len(info['data']['rows'])),
            metric('occurrences','novel',info['data']['info']['occurrences'],len({v for r in info['data']['rows'] for v in r['pair']})),
            metric('verified','models',1,len(pilots)),
            metric('errors','known choices',sum((s['accuracy'],s['both']) != result for s,result in
                   zip(tests, [(1.,N),(0.,0),(.5,0)],strict=True)),len(tests)),
            metric('accuracy','near dense',min(near),len(near)*32),
            metric('suffix','prefix',max(r['suffix'] for r in pilots.values()),len(pilots)),
            metric('replay','pilot scores',max(r['diff'] for r in pilots.values()),len(pilots)*32)]


def admitted(paths, info):
    assert all(info[k] == v for k,v in sources(paths).items())
    spec = read(SPEC)
    assert info['observations'] == observations(info)
    assert {k:v[-1] for k,v in records(paths)} == {k:r['sha'] for k,r in info['pilots'].items()}
    for obs,rule in zip(info['observations'],spec['input']+spec['control']+spec['measurement'],strict=True):
        assert all(obs[k] == rule[k] for k in ('metric','group'))
        assert obs['count'] >= rule['min_count']
        v,limit = obs['value'],rule['limit']
        assert {'==':v==limit,'<=':v<=limit,'>=':v>=limit}[rule['op']], obs


def preflight(paths):
    path = paths[0]/'setup.json'
    assert not path.exists()
    ident = sources(paths)
    gpu = read(paths[4]/'verified.json')['widths']['2048']['device']
    assert device(gpu['name']) == gpu
    meta, bundle = data(paths, False)
    rebuilt, other = data(paths, True)
    assert rebuilt == meta
    assert all(a == b and np.array_equal(x,y) for (a,x),(b,y) in zip(bundle,other,strict=True))
    pilots = {}
    for label,model,sha in readers(paths):
        a = names.scores(model,*bundle[2])
        b = names.scores(model,*other[2],True)
        pilots[label] = dict(sha=sha, raw=a.tolist(), stats=audit.summary(audit.outcomes(a,bundle[2][0])),
                             suffix=names.suffix(model,*bundle[2]), diff=float(np.abs(a-b).max()))
        print(label, pilots[label]['stats']['accuracy'])
    info = dict(**ident, pilots=pilots, data=meta, device=gpu, controls=names.story_name.controls(meta['rows']))
    info['observations'] = observations(info)
    write(path, info)
    print(info['observations'])
    admitted(paths, info)


def evaluate(model, rows, ids, independent):
    # Score pairs of stories as in F168. Discard any padding before statistics.
    if len(rows) % 2:
        raw = names.scores(model, rows+rows[-1:], np.concatenate([ids,ids[-1:]]), independent)
        assert np.array_equal(raw[-1],raw[-2])
        raw = raw[:-1]
    else:
        raw = names.scores(model, rows, ids, independent)
    return raw


def measures(raw, rows):
    assert len(raw) == len(rows) == N
    groups = [(0,N), (0,CASES[0]), (CASES[0],sum(CASES[:2])), (sum(CASES[:2]),N)]
    stats = []
    for a,b in groups:
        check = audit.summary(audit.outcomes(raw[a:b],rows[a:b]))
        audit.compare_stats(names.story_name.measures(raw[a:b],rows[a:b])[0],check)
        stats.append(check)
    return stats


def interval(success, baseline, pairs, draws):
    # Resampling a name pair retains all its stories, including both variants.
    d = np.asarray(success,dtype=float)-np.asarray(baseline,dtype=float)
    n = np.bincount(pairs)
    assert n.shape == (16,) and np.all(n > 0)
    total = np.bincount(pairs,weights=d)
    reps = total[draws].sum(axis=1)/n[draws].sum(axis=1)
    return float(d.mean()),np.quantile(reps,[.025,.975]).tolist()


def decision(fits):
    rows = [fits[f'Cycle2048-{s}'] for s in SEEDS]
    controls = rows+[fits[f'Dense2048-{s}'] for s in SEEDS]
    if any(f['familiar']['stats'][0]['both'] < N/2 for f in controls):
        return 'weak-control'
    if all(f['invented']['stats'][0]['both'] >= N/2 and f['ci'][0] >= -.1 for f in rows):
        return 'retained'
    if all(f['ci'][1] < -.1 for f in rows):
        return 'deficit'
    return 'uncertain'


def inspect_score(rec, meta, draws):
    fam, new = rec['familiar'], rec['invented']
    for scores in (fam, new):
        assert measures(np.asarray(scores['raw']),meta['rows']) == scores['stats']
    hits = [audit.outcomes(v['raw'],meta['rows'])['both'] for v in (new,fam)]
    return interval(*hits,meta['pair_ids'],draws)


def run(paths, verify):
    start = time.monotonic()
    out = paths[0]
    info = read(out/'setup.json')
    admitted(paths,info)
    assert info['device'] == device(info['device']['name'])
    meta,bundle = data(paths,verify)
    assert meta == info['data']
    earlier = read(paths[4]/'verified.json')['widths']['2048']['fits']
    rawfile = out/'scores.json'
    setup = digest(out/'setup.json')
    if verify:
        saved = read(rawfile)
        assert saved['setup'] == setup and saved['fits'].keys() == info['pilots'].keys()
    else:
        assert not rawfile.exists()
    fits = {}
    for label,model,sha in readers(paths):
        values = dict(sha=sha)
        errors = []
        for key,(rows,ids) in zip(('familiar','invented'), bundle[:2], strict=True):
            raw = evaluate(model,rows,ids,verify)
            if key == 'familiar' and label in earlier:
                previous = np.asarray(earlier[label]['raw'])[[r['source'] for r in meta['rows']]]
                errors.append(float(np.abs(previous-raw).max()))
            stats = measures(raw,rows)
            if verify:
                recorded = saved['fits'][label]
                assert sha == recorded['sha']
                errors.append(float(np.abs(np.asarray(recorded[key]['raw'])-raw).max()))
                for a,b in zip(stats, recorded[key]['stats'],strict=True):
                    assert a.keys() == b.keys() and all(abs(a[k]-b[k]) < 1e-7 for k in a)
            values[key] = dict(raw=raw.tolist(),stats=stats)
        values['error'] = max(errors,default=0.)
        assert values['error'] <= 1e-7
        fits[label] = values
        print(label, *(values[k]['stats'][0]['both'] for k in ('familiar','invented')),values['error'])
        assert time.monotonic()-start < 300
    assert fits.keys() == info['pilots'].keys()
    result = dict(setup=setup, fits=fits, seconds=time.monotonic()-start)
    if verify:
        assert result['seconds']+saved['seconds'] <= 300
        result['scores'] = digest(rawfile)
        write(out/'replayed.json',result)
    else:
        write(rawfile,result)


def report(paths):
    out = paths[0]
    info = read(out/'setup.json')
    admitted(paths,info)
    meta,bundle = data(paths,False)
    assert info['data'] == meta
    raw,check = read(out/'scores.json'), read(out/'replayed.json')
    assert raw['setup'] == check['setup'] == digest(out/'setup.json')
    assert check['scores'] == digest(out/'scores.json')
    fits = raw['fits']
    assert fits.keys() == check['fits'].keys() == info['pilots'].keys()
    draws = np.random.default_rng(170).integers(0,16,(5000,16))
    for label,r in fits.items():
        other = check['fits'][label]
        assert r['sha'] == other['sha'] == info['pilots'][label]['sha']
        assert max(r['error'],other['error']) <= 1e-7
        for k in ('familiar','invented'):
            assert np.max(np.abs(np.subtract(r[k]['raw'],other[k]['raw']))) <= 1e-7
        r['gap'],r['ci'] = inspect_score(r,meta,draws)
        assert (r['gap'],r['ci']) == inspect_score(other,meta,draws)
    prefixes = [x[row['original'],0,:row['target']].tobytes().decode() for row,x in zip(*bundle[0],strict=True)]
    verdict = decision(fits)
    write(out/'verified.json',dict(**meta,setup=raw['setup'],scores=check['scores'],
        replay=digest(out/'replayed.json'),fits=fits,prefixes=prefixes,verdict=verdict))
    print(verdict)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Use Python with assertions')
    paths = tuple(map(Path,sys.argv[2:]))
    paths[0].mkdir(parents=True,exist_ok=True)
    mode = sys.argv[1]
    if mode in ('run','verify'):
        run(paths,mode == 'verify')
    else:
        {'preflight':preflight,'report':report}[mode](paths)
