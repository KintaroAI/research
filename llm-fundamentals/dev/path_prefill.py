"""F240. Parallel prompt inference with all-token Key4 in the last layer."""
from collections import defaultdict
from itertools import permutations
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
import triton

import audit240
from crossed_graph import digest,write
import forest_paths as previous
import key4_kernel as key

window,scatter,frozen,shift = previous.window,previous.scatter,previous.frozen,previous.shift
fold,src = window.fold,window.src
SPEC = frozen.HERE.parent/'tasks/00228-path-prefill.json'
F236 = '8f26450e88df712f67b6f2a47709a2ec0362b8aaa3cc1cfb025cfa1dc26bd4ae'
T,B = audit240.T,audit240.B
ARMS = audit240.ARMS
ORDERS = tuple(permutations(ARMS))


def bind(cache,archive,prior,base,scattered,forest,paths):
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    meta,cases,pilots,report,_,control = window.bind(cache,archive,prior,base,scattered,forest)
    assert digest(paths/'verified.json')==F236
    saved = frozen.load(paths/'verified.json')
    assert digest(paths/'setup.json')==saved['setup']
    old = frozen.load(paths/'setup.json')
    assert all(old[k]==meta[k] for k in ('weights','report','stream','gpu','torch'))
    assert old['code']==frozen.sources(*old['code'])
    assert shift.admitted(frozen.load(previous.SPEC),old['observations'])
    meta['code'].update(old['code'])
    meta['code'].update(frozen.sources('key4_kernel','path_prefill','audit240','test_path_prefill'))
    meta.update(spec_sha256=digest(SPEC),f236=F236,triton=triton.__version__,
                uuid=str(torch.cuda.get_device_properties(0).uuid),cuda=torch.version.cuda)
    assert all(r['gap']>=640 for r in cases[0][128:]+pilots[0][4:])
    return (meta,(cases[0][128:],cases[1][128:]),(pilots[0][4:],pilots[1][4:]),
            report,control,saved['results'])


def choose(model,tokens):
    """Choose launch shape on the same two pilot prompts. Never score for tuning."""
    key.install(model,'Recent')
    _,z = previous.path.layers(model,tokens)
    times = {'1':[],'2':[]}
    for w in (1,2):
        for _ in range(3):
            y = key.attend(z,w)
            assert torch.isfinite(y).all()
    for w in (1,2,2,1)*3:
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(4):
            key.attend(z,w)
        torch.cuda.synchronize()
        times[str(w)].append((time.perf_counter()-start)/4)
    return dict(warps=int(min(times,key=lambda w:np.median(times[w]))),times=times)


def pilot_scores(model,rows,ids):
    """Use F236 exactly for the targeted reference, with two stories per batch."""
    scores = []
    for j in (0,2):
        tokens = ids[j:j+2].flatten(0,2).long().cuda()
        batch,pos,_,_ = previous.requests(rows[j:j+2])
        bank,x,_ = previous.setup_bank(model,tokens,batch,pos)
        y,_,_ = bank.read('Key4')
        logits = previous.path.logits(model,x,y)
        target = tokens[batch,np.asarray(pos)+1]
        scores.append(previous.reduce_scores(logits,target,batch,2,True))
    return np.concatenate(scores)


def preflight(archive,pilots,report,control,ref):
    obs = defaultdict(list)
    obs['layout'] = list(audit240.layout())
    tokens = pilots[1][:2,0,0].long().cuda()
    tuning = choose(frozen.frozen(archive,1461),tokens)
    print('launch',tuning,flush=True)
    for s in scatter.SEEDS:
        model = frozen.frozen(archive,int(s))
        obs['dense'].append(int(src.pairs(np.asarray(ref[s]['Dense']['scores'])).sum()))
        for a in ('Dense','Recent'):
            one = src.text_score(key.install(model,a),report,False)
            obs['text'].extend(abs(np.subtract(one['windows'],control[s][a]['text']['windows'])))
        goal = pilot_scores(model,*pilots)
        key.install(model,'Key4',tuning['warps'])
        obs['pilot'].extend(abs(goal-scatter.score(model,*pilots)).ravel())
        edit = scatter.check_pilot(model,*pilots)
        obs['future'].append(edit['future'])
        obs['visible'].append(edit['visible'])
        assert edit['score']<=1.e-6
        audit240.rows(model,tokens,obs)
        print('checked',s,max(obs['row']),max(obs['pilot']),flush=True)
        del model
    return shift.observations(frozen.load(SPEC),obs),tuning


def summarize_time(trials):
    with patch.object(fold,'ORDERS',ORDERS):
        result = fold.speed(trials)
    rows = [{r['arm']:r['seconds'] for r in trial} for trial in trials]
    result['Key4']['vs_recent'] = float(np.median([r['Recent']/r['Key4'] for r in rows]))
    return result


def benchmark(model,report,warps):
    trials = []
    pairs = report[:-1].view(32,T).split(2)
    for order in ORDERS:
        trial = []
        for arm in order:
            window.study.clear()
            key.geometry.cache_clear()
            key.install(model,arm,warps)
            warm = model(pairs[0])
            assert torch.isfinite(warm).all()
            del warm
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            resident = torch.cuda.memory_allocated()
            start = time.perf_counter()
            for x in pairs:
                model(x)
            torch.cuda.synchronize()
            seconds = time.perf_counter()-start
            trial.append(dict(arm=arm,seconds=seconds,resident=resident,
                              peak=torch.cuda.max_memory_allocated()))
        print('order',[(r['arm'],round(r['seconds'],4)) for r in trial],flush=True)
        trials.append(trial)
    window.study.clear()
    key.geometry.cache_clear()
    return dict(trials=trials,summary=summarize_time(trials))


def work(trace):
    """Aggregate 32 passages, four heads and four layers, including duplicate dots."""
    assert len(trace)==16
    starts = torch.bincount(torch.cat(trace).flatten().long()).tolist()
    assert all(not c or i in (2,4,8,16,32) for i,c in enumerate(starts))
    splits = sum(c*(i.bit_length()-1) for i,c in enumerate(starts))
    recent = key.tree.work(T,'Recent')
    _,count,codes,widths = key.layout(T)
    n = len(count)
    depth = int(widths.max()).bit_length()-1
    rows = (n-2)*B
    scale = 4*32
    assert sum(starts)==rows*scale*4
    rank = B*int(count.sum())
    rank_rect = rows*codes.shape[1]
    base = recent['legal']*scale
    padded = (recent['rectangles']+rank_rect+2*depth*4*rows)*scale
    return dict(starts={str(i):c for i,c in enumerate(starts) if c},
                splits=splits,live=base+splits,dots=base+rank*scale+2*splits,
                padded=padded,base=base,base_padded=recent['rectangles']*scale,
                rank=rank*scale,rank_padded=rank_rect*scale,
                dense=4*T*(T+1)//2*scale,archive_bytes=2*T*2*256*4,
                rank_bytes_pair=rank_rect*4*2*4)


def compare(a,b):
    expected = np.asarray(b['scores'])
    diff = abs(a-expected)
    flips = np.sign(a[:,:,0]-a[:,:,1])!=np.sign(expected[:,:,0]-expected[:,:,1])
    return dict(max=float(diff.max()),mean=float(diff.mean()),over=int((diff>.001).sum()),
                pair_flips=int((src.pairs(a)!=src.pairs(expected)).sum()),
                preference_flips=int(flips.sum()))


def evaluate(model,cases,report,ref,warps,previous_run):
    rows,ids = cases
    replay = previous_run is not None
    records,raw = {},{}
    pooled = np.array([r['complete']!=4 for r in ref['Base']['cost']['stories']])
    assert int(pooled.sum())==46
    trace = []
    for a in ARMS:
        key.install(model,a,warps)
        values = scatter.score(model,rows,ids,independent=replay)
        if a=='Key4':
            key.install(model,a,warps,trace)
        loss = src.text_score(model,report,replay)
        if a=='Key4':
            model.layers[-1].trace = None
        if replay:
            saved = previous_run['records'][a]
            np.testing.assert_allclose(values,saved['scores'],rtol=0,atol=1e-6)
            for k in ('windows','bpb','edge'):
                np.testing.assert_allclose(loss[k],saved['text'][k],rtol=0,atol=1e-8)
            values = np.array(saved['scores'])
            loss = saved['text']
        raw[a] = values
        agreement = compare(values,ref['Base' if a=='Recent' else a])
        if a!='Key4':
            assert agreement['max']<=.001 and not agreement['pair_flips']
        records[a] = dict(shift.describe(values,rows),scores=values.tolist(),text=loss,
                          pooled=int(src.pairs(values)[pooled].sum()),f236=agreement)
        print(a,records[a]['both'],loss['bpb'],agreement,flush=True)
    r = records['Key4']
    draws = np.random.default_rng(240).integers(0,128,(5000,128))
    td = np.random.default_rng(240).integers(0,32,(5000,32))
    r['vs_recent'] = shift.paired(raw['Key4'],raw['Recent'],draws)
    r['text_gain'] = {a:fold.paired(records,a,'Key4',td) for a in ('Recent','Dense')}
    return records,work(trace)


@torch.inference_mode()
def main(mode,out,cache,archive,*sources):
    if not __debug__:
        raise RuntimeError('verification required')
    meta,cases,pilots,report,control,ref = bind(cache,archive,*sources)
    setup = out/'setup.json'
    out.mkdir(parents=True,exist_ok=True)
    if mode=='preflight':
        obs,tuning = preflight(archive,pilots,report,control,ref)
        print(obs,flush=True)
        write(setup,dict(**meta,observations=obs,tuning=tuning))
        return
    assert mode in ('run','verify')
    old = frozen.load(setup)
    assert all(old[k]==v for k,v in meta.items())
    assert shift.admitted(frozen.load(SPEC),old['observations'])
    warps = old['tuning']['warps']
    replay = mode=='verify'
    saved = frozen.load(out/'scores.json') if replay else None
    results = {}
    fidelity = quality = speed = True
    for s in scatter.SEEDS:
        m = frozen.frozen(archive,int(s))
        earlier = saved['results'][s] if replay else None
        rec,cost = evaluate(m,cases,report,ref[s],warps,earlier)
        for arm in ('Dense','Recent'):
            np.testing.assert_allclose(rec[arm]['text']['windows'],control[s][arm]['text']['windows'],
                                       rtol=0,atol=1e-6)
        timing = earlier['timing'] if replay else benchmark(m,report,warps)
        assert timing['summary']==summarize_time(timing['trials'])
        r = rec['Key4']
        f = r['f236']
        fidelity &= f['max']<=.001 and f['pair_flips']==0 and f['preference_flips']==0
        quality &= (r['vs_recent']['gain']>=.05 and r['vs_recent']['ci'][0]>0 and
                    r['text_gain']['Recent']['gain']>=-.005)
        speed &= timing['summary']['Key4']['speedup']>=1.25
        results[s] = dict(records=rec,work=cost,timing=timing)
        print(s,timing['summary'],flush=True)
        del m
    result = dict(setup=digest(setup),results=results,fidelity=fidelity,quality=quality,speed=speed,
                  decision='success' if fidelity and quality and speed else 'negative')
    audit240.decisions(result)
    if replay:
        assert result==saved
    write(out/('verified.json' if replay else 'scores.json'),result)
    print(mode,result['decision'],result['quality'],result['speed'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
