"""F228. Frozen Dense and age bands on fresh names in 32 balanced earlier pages."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

import audit228
from crossed_graph import digest, write
import fold_front as front
import story_corpus as corpus

names, frozen = front.names, front.frozen
SPEC = frozen.HERE.parent / 'tasks/00216-fold-scatter.json'
F157 = 'f76703420e742f700b7c81c91a7b9e2b0dea74881177af10b8474c0eb02aab88'
F158_SETUP = '2e0c31157c53724ebc0ec7ac5900049b891f030af17d8448c488f89cd866ee42'
F223 = '31bab9d2d723814967884abf3a1912a54a068260ea8438914f58cdc2521bff23'
SHARDS = {
    'data24.json': '7ee5a90d71b9b4a60719f498c31ea0d31f4ddb5ca38a20ec581f610f0bb64487',
    'data25.json': 'b5e57c49e772add7e3919a0ab1b2ddd34f1fd28bd3905fc4a4d5fa204e43df07',
}
SEEDS = ('1461', '1462')
ARMS = ('Dense', 'Fold128', 'Front64')
GAPS = {'medium': slice(0, 128), 'far': slice(128, 256)}
T = 8192


def sources(cache, archive, prior, control):
    """Pin the same inputs and kernels. Only the older Dense weights are required."""
    assert digest(SPEC.with_suffix('.md')) == frozen.load(SPEC)['plan_sha256']
    assert digest(archive/'verified.json') == F157
    assert digest(prior/'setup.json') == F158_SETUP
    assert digest(control/'verified.json') == F223
    assert digest(control/'setup.json') == frozen.load(control/'verified.json')['setup']
    evidence = frozen.load(control/'setup.json')
    assert evidence['code'] == frozen.sources(*evidence['code'])
    assert evidence['torch'] == str(torch.__version__)
    assert digest(archive/'setup.json') == frozen.load(archive/'verified.json')['setup_sha']
    frozen.inputs(cache, archive, 'report')
    assert torch.get_float32_matmul_precision() == 'highest'
    assert '3090' in torch.cuda.get_device_name()
    return dict(spec_sha256=digest(SPEC), f157=F157, f158=F158_SETUP, f223=F223,
                code={**evidence['code'], **frozen.sources('fold_scatter', 'audit228', 'crossed_graph')},
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                report=frozen.STREAM['report'], weights={str(k):v for k,v in frozen.WEIGHTS.items()})


def select(archive, prior):
    """One-time scan. Do not use a model or select on its predictions."""
    original = frozen.load(prior/'setup.json')
    old = original['rows'] + original['pilot']
    assert len(old) == 544 and original['selection']['eligible'][-1] == 167
    manifest = frozen.load(archive/'setup.json')['corpus']
    assert not (manifest['shards'].keys() & SHARDS.keys())
    reserved = {bytes.fromhex(r['doc']) for r in old}
    templates = {r['template'] for r in old}
    for key, ref in manifest['shards'].items():
        raw = (corpus.BASE/key).read_bytes()
        assert sha256(raw).hexdigest() == ref
        reserved.update(corpus.canonical(x['story']) for x in json.loads(raw))
    print('Reserved canonical documents', len(reserved), flush=True)
    keep = {2: [], 3: []}
    seen = set()
    opened = {}
    excluded = 0
    assert names.probe.T == names.audit.WIDTH == 2048
    for key, ref in SHARDS.items():
        raw = (corpus.BASE/key).read_bytes()
        assert sha256(raw).hexdigest() == ref
        opened[key] = ref
        for i, item in enumerate(json.loads(raw)):
            text = item['story'].strip()
            doc = corpus.canonical(text)
            if doc in reserved or doc in seen:
                excluded += 1
                continue
            seen.add(doc)
            r = max(names.probe.proposals(text), key=lambda v:v['gap'], default=None)
            if r is None or r['template'] in templates or r['group'] not in keep:
                continue
            templates.add(r['template'])
            group = keep[r['group']]
            if len(group) < 132:
                assert names.audit.candidate(text) == {**r, 'pair':list(r['pair'])}
                group.append(dict(r, index=i, doc=doc.hex(), shard=key))
            if min(map(len, keep.values())) == 132:
                break
        print(key, 'selected', [len(v) for v in keep.values()], flush=True)
        if min(map(len, keep.values())) == 132:
            break
    assert len(keep[2]) == len(keep[3]) == 132
    chosen = keep[2][:128] + keep[3][:128] + keep[2][128:] + keep[3][128:]
    assert len({r['doc'] for r in chosen}) == len({r['template'] for r in chosen}) == 264
    assert not any(bytes.fromhex(r['doc']) in reserved for r in chosen)
    return chosen, dict(shards=opened, reserved=len(reserved), excluded=excluded)


def locations():
    rng = np.random.default_rng(228)
    pages = np.repeat(np.arange(16,48),4)
    positions = []
    for _ in GAPS:
        positions.extend(rng.permutation(pages)*128 + rng.integers(0,128,len(pages)))
    positions.extend(np.tile(np.arange(16,48,8),2)*128 + rng.integers(0,128,8))
    return list(map(int,positions))


def move(original, report):
    rows = []
    for i,(r,first) in enumerate(zip(original, locations(), strict=True)):
        start = first-r['first']
        idx = 768+i if i < 256 else 496+i-256
        assert 2 <= start <= 6143
        prefix = report[idx*T:idx*T+start-2].lower()
        counts = [len(re.findall(rb'\b'+re.escape(n.lower().encode())+rb'\b',prefix))
                  for n in r['pair']]
        rows.append(dict(r, first=first, target=start+r['target'], page=first//128,
                         start=start, report_row=idx, prefix_counts=counts))
    return rows


def pack(rows, report, shards):
    """Rebuild 8K rows on disk identities without access to training shards."""
    records = {}
    for key, ref in shards.items():
        assert SHARDS[key] == ref
        blob = (corpus.BASE/key).read_bytes()
        assert sha256(blob).hexdigest() == ref
        records[key] = json.loads(blob)
    out = np.zeros((len(rows),2,2,T),np.uint8)
    for i,r in enumerate(rows):
        text = records[r['shard']][r['index']]['story'].strip()
        assert corpus.canonical(text).hex() == r['doc']
        begin = r['report_row']*T
        prefix = report[begin:begin+r['start']-2]+b'\n\n'
        a,b = r['first'],r['target']
        n = len(r['pair'][0])
        merged = prefix + text.encode()
        for j,earlier in enumerate(r['pair']):
            for k,answer in enumerate(r['pair']):
                data = merged[:a]+earlier.encode()+merged[a+n:b]+answer.encode()
                assert len(data) == b+n <= T
                out[i,j,k,:len(data)] = np.frombuffer(data, np.uint8)
    audit228.inputs(rows, records, report, out)
    return torch.from_numpy(out)


def fixtures(out, cache):
    """Restore 256 report rows (medium then far) without reading any training shards."""
    folder = Path(out)
    if (folder/'verified.json').is_file():
        assert frozen.load(folder/'verified.json')['setup'] == digest(folder/'setup.json')
    setup = frozen.load(folder/'setup.json')
    report = (Path(cache)/'report.bin').read_bytes()
    assert sha256(report).hexdigest() == setup['report'] == frozen.STREAM['report']
    rows = setup['rows']
    ids = pack(rows, report, setup['selection']['shards'])
    assert sha256(ids.numpy()).hexdigest() == setup['stream']
    return rows, ids


@torch.inference_mode()
def score(model, rows, ids, independent=False):
    """Raw [story, supplied name, candidate] log2 scores, using a preconfigured reader."""
    assert ids.shape == (len(rows), 2, 2, T) and len(rows) % 2 == 0
    with names.normalized(capacity=T):
        device = model.embed.weight.device
        if independent:
            values = names.audit.log_scores(model, rows, ids.numpy(), False, device)
        else:
            values = names.probe.score(model, rows, ids, device=device)
    assert values.shape == (len(rows),2,2) and np.isfinite(values).all()
    return values


def costs(raw):
    return -raw.diagonal(axis1=1,axis2=2).mean(axis=1)


def group(rows, raw):
    if not rows:
        return dict(n=0)
    return dict(**names.measure(raw, rows), correct_bits=float(costs(raw).mean()),
                swapped_bits=float(costs(raw[:,::-1]).mean()))


def quartiles(rows):
    return (np.array([r['page'] for r in rows])-16)//8


def record(rows, scores):
    """Metrics used for all comparisons, controlling the earlier spelling in both directions."""
    result = dict(scores=np.asarray(scores).tolist())
    for gap, part in GAPS.items():
        sub,raw = rows[part],np.asarray(scores)[part]
        previous = np.array([any(r['prefix_counts']) for r in sub])
        categories = {f'Q{k+1}':quartiles(sub)==k for k in range(4)}
        categories.update(prior=previous,clear=~previous)
        cells = {k:group([r for r,yes in zip(sub,mask) if yes], raw[mask])
                 for k,mask in categories.items()}
        result[gap] = dict(**group(sub,raw), groups=cells)
    return result


def draw(rows):
    """Whole-story bootstrap within page. All arms and starts use the same draws."""
    pages = np.array([r['page'] for r in rows])
    if len(pages) != 128 or sorted(pages) != list(np.repeat(np.arange(16,48),4)):
        raise ValueError('unbalanced page grid')
    ids = np.argsort(pages, kind='stable').reshape(32,4)
    choices = np.random.default_rng(228).integers(0,4,(5000,32,4))
    return ids[np.arange(32)[None,:,None],choices].reshape(5000,128)


def compare(rows, scores, reference):
    """Paired counts, bootstrapped differences and the registered threshold in each gap."""
    result = {}
    for gap,part in GAPS.items():
        sub,raw,ref = rows[part],np.asarray(scores)[part],np.asarray(reference)[part]
        ids = draw(sub)
        def ci(x):
            return np.percentile(x[ids].mean(axis=1),[2.5,97.5]).tolist()
        new,earlier = (front.src.pairs(s).astype(bool) for s in (raw,ref))
        diff = new.astype(float)-earlier
        bits = costs(raw)-costs(ref)
        match = 5*new.sum() >= 4*earlier.sum()
        result[gap] = dict(shared=int((new & earlier).sum()), won=int((new & ~earlier).sum()),
                           lost=int((~new & earlier).sum()), gain=float(diff.mean()), ci=ci(diff),
                           bit_change=float(bits.mean()), bit_ci=ci(bits),
                           passed=bool(match and earlier.sum() and group(sub,raw)['median']>0))
    return result


@torch.inference_mode()
def timed(model, rows, ids):
    score(model, rows[:2], ids[:2])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    raw = score(model, rows, ids)
    torch.cuda.synchronize()
    measurement = dict(seconds=time.perf_counter()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20)
    return dict(**record(rows,raw), timing=measurement)


@torch.inference_mode()
def check_pilot(model, rows, ids):
    raw = score(model,rows,ids)
    proof = score(model,rows,ids,independent=True)
    # For every page quartile and gap, alter the second mention and
    # later bytes. All preceding logits must be identical.
    x = ids[:,0,0].long().cuda()
    mask = torch.arange(T,device=x.device)[None,:] >= torch.tensor(
        [r['target'] for r in rows],device=x.device)[:,None]
    changed = torch.where(mask,(x+107)%256,x)
    diff = (model(x)-model(changed)).abs().amax(-1)
    return dict(future=float(diff.masked_fill(mask,0).max()),
                visible=float(diff.masked_fill(~mask,0).amax(1).min()),
                score=float(np.max(abs(raw-proof))))


def observations(dense, pilot):
    stats = [r[g] for r in dense.values() for g in GAPS]
    cells = [row['groups'][f'Q{i+1}']['both'] for row in stats for i in range(4)]
    checks = [v for row in pilot.values() for v in row.values()]
    rows = [
        ('errors','inputs',0,1056),('errors','overlap',0,264),('errors','balance',0,64),
        ('errors','oracle',0,256),
        ('min','dense',min(r['both'] for r in stats),len(stats)),
        ('min','quartile',min(cells),len(cells)),
        ('min','influence',min(r['median'] for r in stats),len(stats)),
        ('errors','layout',0,4),
        ('max','future',max(r['future'] for r in checks),len(checks)),
        ('min','visible',min(r['visible'] for r in checks),len(checks)),
        ('max','score',max(r['score'] for r in checks),len(checks)*32)]
    return [dict(metric=m,group=g,value=v,count=n) for m,g,v,n in rows]


def require(obs):
    spec = frozen.load(SPEC)
    for r,target in zip(obs,spec['input']+spec['control']+spec['measurement'],strict=True):
        assert all(r[k]==target[k] for k in ('metric','group'))
        assert r['count'] >= target['min_count']
        x,y = r['value'],target['limit']
        assert {'==':x==y,'<=':x<=y,'>=':x>=y,'>':x>y}[target['op']], (r,target)


def preflight(out, cache, archive, prior, info):
    original, metadata = select(archive, prior)
    report = (cache/'report.bin').read_bytes()
    rows = move(original,report)
    ids = pack(rows,report,metadata['shards'])
    assert [r['group'] for r in rows] == [2]*128+[3]*128+[2]*4+[3]*4
    pilots,px = rows[256:],ids[256:]
    rows,ids = rows[:256],ids[:256]
    for sl in GAPS.values():
        draw(rows[sl])
    assert [r['page'] for r in pilots]==[16,24,32,40]*2
    oracle,rev,bias = names.probe.controls(rows)
    assert oracle['both']==rev['reversed']==len(rows) and bias['both']==0
    checks,dense = {},{}
    with front.readers() as f:
        for arm in ARMS[1:]:
            for w in (1,4):
                front.check_layout(T,w,arm)
        f.geometry.cache_clear()
        for s in SEEDS:
            model = frozen.frozen(archive,int(s))
            assert not model.training and not any(v.requires_grad for v in model.parameters())
            checks[s] = {}
            for arm in ARMS:
                f.install(model,arm)
                checks[s][arm] = check_pilot(model,pilots,px)
            print('Pilot',s,checks[s],flush=True)
            f.install(model,'Dense')
            f.geometry.cache_clear()
            dense[s] = result = timed(model,rows,ids)
            print('Dense',s,[(g,result[g]['both'],result[g]['median']) for g in GAPS],flush=True)
            del model
    obs = observations(dense,checks)
    write(out/'dense.json',dense)
    write(out/'setup.json',dict(**info,rows=rows,pilot=pilots,selection=metadata,
         stream=sha256(ids.numpy()).hexdigest(),pilot_stream=sha256(px.numpy()).hexdigest(),
         dense=digest(out/'dense.json'),observations=obs,pilot_checks=checks))
    print('Setup',obs,flush=True)


def summary(results):
    passed = {a:all(results[s][a]['comparison'][g]['passed'] for s in SEEDS for g in GAPS)
              for a in ARMS[1:]}
    return dict(passed=passed, decision='success' if passed['Fold128'] else 'negative')


def main(mode, out, cache, archive, prior, control):
    assert __debug__
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    info = sources(cache, archive, prior, control)
    if mode=='preflight':
        return preflight(out,cache,archive,prior,info)
    assert mode in ('run','verify')
    setup = frozen.load(out/'setup.json')
    assert all(setup[k]==v for k,v in info.items())
    assert digest(out/'dense.json')==setup['dense']
    dense = frozen.load(out/'dense.json')
    assert observations(dense,setup['pilot_checks'])==setup['observations']
    require(setup['observations'])
    rows,ids = fixtures(out,cache)
    replay = mode=='verify'
    saved = frozen.load(out/'scores.json') if replay else None
    results = {}
    with front.readers() as f:
        for s in SEEDS:
            model = frozen.frozen(archive,int(s))
            data = results[s] = {}
            for arm in ARMS:
                f.install(model,arm)
                if replay:
                    raw = score(model,rows,ids,independent=True)
                    ref = saved['results'][s][arm]
                    np.testing.assert_allclose(raw,ref['scores'],atol=1e-6,rtol=0)
                    result = dict(**record(rows,ref['scores']),timing=ref['timing'])
                else:
                    result = dense[s] if arm=='Dense' else timed(model,rows,ids)
                if arm=='Dense':
                    assert result == dense[s]
                else:
                    result['comparison'] = compare(rows,result['scores'],dense[s]['scores'])
                data[arm] = result
                print(s,arm,[(g,result[g]['both'],result[g]['correct_bits']) for g in GAPS],flush=True)
            del model
    final = dict(setup=digest(out/'setup.json'),results=results,summary=summary(results))
    if replay:
        assert final == saved
    write(out/('verified.json' if replay else 'scores.json'),final)
    print(mode,final['summary'])


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
