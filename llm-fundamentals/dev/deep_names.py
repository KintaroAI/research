"""F235. Move the entire earlier name beyond all direct reads at every answer query."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

import audit235
from crossed_graph import digest, write
import fold_scatter as scatter
import forest_window as window
import story_corpus as corpus

frozen, front, names = scatter.frozen, scatter.front, scatter.names
SPEC = frozen.HERE.parent/'tasks/00223-deep-names.json'
SEEDS, T = scatter.SEEDS, scatter.T
ARMS = ('Dense','Recent','Window','Fold128')
PAGES = np.arange(20,52)


def inputs(cache,archive,prior,base):
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    assert digest(archive/'verified.json')==scatter.F157
    assert digest(archive/'setup.json')==frozen.load(archive/'verified.json')['setup_sha']
    assert digest(prior/'setup.json')==scatter.F158_SETUP
    assert digest(base/'verified.json')==window.F228
    assert digest(base/'setup.json')==frozen.load(base/'verified.json')['setup']
    last = frozen.load(base/'setup.json')
    assert last['code']==frozen.sources(*last['code'])
    assert last['torch']==str(torch.__version__) and last['report']==frozen.STREAM['report']
    extra = frozen.sources('deep_names','audit235','forest_attention','forest_frontier','forest_window',
                           'prompt_shift','audit230','audit234','story_corpus')
    stream = frozen.inputs(cache,archive,'report').tobytes()
    return dict(spec_sha256=digest(SPEC),f157=scatter.F157,f158=scatter.F158_SETUP,
                f228=window.F228,report=last['report'],code={**last['code'],**extra},
                torch=last['torch'],weights=last['weights'],gpu=last['gpu']),stream


def report_size(eligible):
    count = min(128,32*((eligible-8)//32))
    if count<64:
        raise ValueError(f'Only {eligible} cases found. Stop before scoring.')
    return count


def select(archive,prior,base):
    """Use no model. First occurrences in shard order and source order, excluding prior material."""
    a,b = (frozen.load(path/'setup.json') for path in (prior,base))
    old = a['rows']+a['pilot']+b['rows']+b['pilot']
    excluded = dict(frozen.load(archive/'setup.json')['corpus']['shards'])
    excluded.update(b['selection']['shards'])
    excluded['data01.json'] = a['selection']['data01']
    assert sorted(excluded)==[f'data{i:02}.json' for i in (*range(25),49)]
    seen = set()
    for key,ref in sorted(excluded.items()):
        blob = (corpus.BASE/key).read_bytes()
        assert sha256(blob).hexdigest()==ref
        seen.update(corpus.canonical(x['story']) for x in json.loads(blob))
    assert all(bytes.fromhex(r['doc']) in seen for r in old)
    templates = {r['template'] for r in old}
    cardinality = len(seen)
    print('Reserved canonical documents',cardinality,flush=True)
    chosen,texts,opened = [],[],{}
    assert names.probe.T==names.audit.WIDTH==2048
    for number in range(25,49):
        key = f'data{number}.json'
        blob = (corpus.BASE/key).read_bytes()
        opened[key] = sha256(blob).hexdigest()
        if key in scatter.SHARDS:
            assert opened[key]==scatter.SHARDS[key]
        for i,item in enumerate(json.loads(blob)):
            text = item['story'].strip()
            # The shortest possible prefix through the second name has 1,287 bytes.
            if len(text.encode())<1287:
                continue
            doc = corpus.canonical(text)
            if doc in seen:
                continue
            seen.add(doc)
            r = max(names.probe.proposals(text),key=lambda z:z['gap'],default=None)
            if r is None or r['gap']<1281 or r['template'] in templates:
                continue
            assert names.audit.candidate(text)=={**r,'pair':list(r['pair'])}
            templates.add(r['template'])
            chosen.append(dict(r,index=i,doc=doc.hex(),shard=key))
            texts.append(text)
            if len(chosen)==136:
                break
        print(key,'eligible',len(chosen),flush=True)
        if len(chosen)==136:
            break
    n = report_size(len(chosen))
    return chosen[:n+8],texts[:n+8],dict(eligible=len(chosen),n=n,shards=opened,
                                         reserved=cardinality,excluded=excluded)


def place(chosen,report):
    """Balance query pages. Limit offsets so the last source byte predates ten full blocks."""
    n = len(chosen)-8
    assert n in (64,96,128)
    rng = np.random.default_rng(235)
    pages = np.r_[rng.permutation(np.repeat(PAGES,n//32)),PAGES[::4]]
    rows = []
    for i,(r,page) in enumerate(zip(chosen,pages,strict=True)):
        offset = int(rng.integers(0,min(127,r['gap']-1281)+1))
        target = int(page)*128+offset+1
        start = target-r['target']
        assert start>=2
        idx = 320+i if i<n else 448+i-n
        prefix = report[idx*T:idx*T+start-2].lower()
        counts = [len(re.findall(rb'\b'+name.lower().encode()+rb'\b',prefix)) for name in r['pair']]
        rows.append(dict(r,target=target,first=start+r['first'],report_row=idx,start=start,
                         page=int(page),offset=offset,prefix_counts=counts))
    return rows


def pack(rows,texts,report):
    out = np.zeros((len(rows),2,2,T),np.uint8)
    for i,(r,text) in enumerate(zip(rows,texts,strict=True)):
        lo = r['report_row']*T
        prefix = report[lo:lo+r['start']-2]+b'\n\n'
        base = prefix+text.encode()
        a,b = r['first'],r['target']
        size = len(r['pair'][0])
        for j,first in enumerate(r['pair']):
            for k,answer in enumerate(r['pair']):
                raw = base[:a]+first.encode()+base[a+size:b]+answer.encode()
                assert len(raw)==b+size<=T
                out[i,j,k,:len(raw)] = np.frombuffer(raw,np.uint8)
    audit235.prompts(rows,texts,report,out)
    return out


def prepare(out,info,report,archive,prior,base):
    chosen,texts,metadata = select(archive,prior,base)
    rows = place(chosen,report)
    packed = pack(rows,texts,report)
    # Store locally to avoid rescanning the source shards for every analysis.
    for name,values in [('stream',packed[:-8]),('pilot_stream',packed[-8:])]:
        values.tofile(out/(name+'.bin'))
        info[name] = sha256(values).hexdigest()
    write(out/'cases.json',dict(**info,rows=rows[:-8],pilot=rows[-8:],selection=metadata))
    print('Prepared',len(rows)-8,'report cases',info['stream'])


def _read(out,info,pilot=False):
    rows = info['pilot' if pilot else 'rows']
    name = 'pilot_stream' if pilot else 'stream'
    data = np.fromfile(out/(name+'.bin'),dtype=np.uint8).reshape(len(rows),2,2,T)
    assert sha256(data).hexdigest()==info[name]
    return rows,torch.from_numpy(data)


def fixtures(out,cache):
    """Reconstruct the fixed report rows and [story, spelling, answer, byte] CPU tensor."""
    out = Path(out)
    setup = frozen.load(out/'setup.json')
    if (out/'verified.json').exists():
        assert frozen.load(out/'verified.json')['setup']==digest(out/'setup.json')
    assert digest(Path(cache)/'report.bin')==setup['report']==frozen.STREAM['report']
    return _read(out,setup)


def maps(rows):
    """Directly inspect the F234 index maps and F223 ranges, then compare to independent maps."""
    for a in ('Recent','Window'):
        assert window.check_layout(62,a)==62
    group_sizes = {}
    for n in range(1,63):
        ends = np.array(front.boundaries(n,'Fold128'))
        labels = front.audit223.labels(n*128,'Fold128')
        np.testing.assert_array_equal(np.diff(ends),np.bincount(labels))
        group_sizes[n] = np.repeat(np.diff(ends),np.diff(ends))
    for w in (1,4):
        front.check_layout(T,w,'Fold128')
    costs = {a:window.tree.work(T,a)['legal'] for a in ('Recent','Window')}
    costs['Fold128'] = window.fold.work(T,'Fold128')['total']['slots']
    assert len(set(costs.values()))==1
    spans = {a:{n:window.audit234.lengths(n,a) for n in range(1,63)}
             for a in ('Recent','Window')}
    coverage = []
    for r in rows:
        widths = []
        for query in range(r['target']-1,r['target']-1+len(r['pair'][0])):
            for w in (1,1,1,4):
                n = query//128-w
                r_sizes,f_sizes = [],[]
                for i in range(r['first'],r['target']-r['gap']):
                    assert i < (query//128-10)*128
                    assert spans['Window'][n][i//128]==0
                    r_sizes.append(spans['Recent'][n][i//128])
                    f_sizes.append(int(group_sizes[n][i]))
                assert min(r_sizes)>1 and min(f_sizes)>1
                widths.append([r_sizes,f_sizes])
        coverage.append(widths)
    return coverage,costs


def draws(rows):
    page = np.array([r['page'] for r in rows])
    n = len(rows)//32
    assert n in (2,3,4) and np.array_equal(np.sort(page),np.repeat(PAGES,n))
    locations = np.argsort(page,kind='stable').reshape(32,n)
    sel = np.random.default_rng(235).integers(0,n,(5000,32,n))
    return locations[np.arange(32)[None,:,None],sel].reshape(5000,len(rows))


def compare(scores,reference,sample):
    a,b = np.asarray(scores),np.asarray(reference)
    x,y = [window.src.pairs(raw).astype(bool) for raw in (a,b)]
    delta = x.astype(float)-y
    bits = scatter.costs(a)-scatter.costs(b)
    def interval(values):
        return np.percentile(values[sample].mean(axis=1),[2.5,97.5]).tolist()
    return dict(won=int((x & ~y).sum()),lost=int((~x & y).sum()),shared=int((x & y).sum()),
                gain=float(delta.mean()),ci=interval(delta),bit_change=float(bits.mean()),bit_ci=interval(bits))


def record(rows,scores):
    raw = np.asarray(scores)
    tags = np.array([(r['page']-20)//8 for r in rows])
    prior = np.array([any(r['prefix_counts']) for r in rows])
    groups = {f'Q{j+1}':tags==j for j in range(4)}
    groups.update(prior=prior,clear=~prior)
    stats = {k:scatter.group([r for r,b in zip(rows,m) if b],raw[m]) for k,m in groups.items()}
    return dict(scores=raw.tolist(),**scatter.group(rows,raw),groups=stats)


def summarize(rows,records):
    sample = draws(rows)
    results = {}
    for s,data in records.items():
        recent,dense = data['Recent'],data['Dense']
        vs = {a+'-'+b:compare(data[a]['scores'],data[b]['scores'],sample)
              for a,b in [(a,'Dense') for a in ARMS[1:]]+[('Recent','Window'),('Recent','Fold128')]}
        transfer = 5*recent['both']>=4*dense['both'] and recent['median']>0
        gain = vs['Recent-Window']['ci'][0]>0
        results[s] = dict(transfer=transfer,gain=gain,vs=vs)
    assert set(results)==set(SEEDS)
    return dict(starts=results,benefit=all(r['gain'] for r in results.values()),
                decision='success' if all(r['transfer'] for r in results.values()) else 'negative')


def gates():
    spec = frozen.load(SPEC)
    return spec['input']+spec['control']+spec['measurement']


def admission(obs):
    for r,g in zip(obs,gates(),strict=True):
        assert (r['metric'],r['group'])==(g['metric'],g['group'])
        assert r['count']>=g['min_count'] and np.isfinite(r['value'])
        x,y = r['value'],g['limit']
        if not {'==':x==y,'<=':x<=y,'>=':x>=y}[g['op']]:
            return False
    return True


def preflight(out,archive,setup,cases,pilots):
    rows,ids = cases
    n = len(rows)
    draws(rows)
    oracle,reverse,bias = names.probe.controls(rows)
    assert oracle['both']==reverse['reversed']==n and bias['both']==0
    assert len({r['template'] for r in rows+pilots[0]})==len({r['doc'] for r in rows+pilots[0]})==n+8
    coverage,costs = maps(rows+pilots[0])
    dense,checks = {},[]
    for s in SEEDS:
        model = frozen.frozen(archive,int(s))
        for arm in ARMS:
            checks.append(scatter.check_pilot(window.install(model,arm),*pilots))
        value = dense[s] = record(rows,scatter.score(window.install(model,'Dense'),rows,ids))
        print(s,'Dense',value['both'],value['median'],flush=True)
        del model
    seen = [(0,4*(n+8)),(0,n+8),(n//32,32),(0,sum(map(len,coverage))),
            (0,n),(0,186),(min(r['both']/n for r in dense.values()),2),
            (min(r['median'] for r in dense.values()),2),(max(r['future'] for r in checks),8),
            (min(r['visible'] for r in checks),8),(max(r['score'] for r in checks),256)]
    obs = [dict(metric=g['metric'],group=g['group'],value=float(v),count=c)
           for g,(v,c) in zip(gates(),seen,strict=True)]
    print('Setup',obs,flush=True)
    write(out/'setup.json',dict(**setup,cases=digest(out/'cases.json'),observations=obs,
                                dense=dense,coverage=coverage,legal=costs,checks=checks))
    print('admitted',admission(obs),flush=True)


@torch.inference_mode()
def main(mode,out,cache,archive,prior,base):
    assert __debug__ and mode in ('prepare','preflight','run','verify')
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    info,report = inputs(cache,archive,prior,base)
    if mode=='prepare':
        return prepare(out,info,report,archive,prior,base)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert info['gpu']==torch.cuda.get_device_name() and torch.get_float32_matmul_precision()=='highest'
    known = frozen.load(out/'cases.json')
    assert all(known[k]==v for k,v in info.items())
    cases,pilots = _read(out,known),_read(out,known,True)
    with window.policies():
        if mode=='preflight':
            return preflight(out,archive,known,cases,pilots)
        path = out/'setup.json'
        setup = frozen.load(path)
        assert all(setup[k]==v for k,v in known.items()) and setup['cases']==digest(out/'cases.json')
        assert admission(setup['observations'])
        replay = mode=='verify'
        saved = frozen.load(out/'scores.json') if replay else None
        records = {}
        for s in SEEDS:
            model = frozen.frozen(archive,int(s))
            data = records[s] = {}
            for arm in ARMS:
                if arm=='Dense' and not replay:
                    result = setup['dense'][s]
                else:
                    raw = scatter.score(window.install(model,arm),*cases,independent=replay)
                    if replay:
                        ref = saved['results'][s][arm]['scores']
                        np.testing.assert_allclose(raw,ref,atol=1e-6,rtol=0)
                        raw = ref
                    result = record(cases[0],raw)
                if arm=='Dense':
                    assert result==setup['dense'][s]
                data[arm] = result
                print(s,arm,result['both'],result['median'],flush=True)
            del model
        output = dict(setup=digest(path),results=records,**summarize(cases[0],records))
        if replay:
            assert saved==output
        write(out/('verified.json' if replay else 'scores.json'),output)
        print(mode,output['decision'],output['benefit'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
