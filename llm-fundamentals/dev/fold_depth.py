"""F233. Restore full attention selectively in the frozen four-layer Fold128 reader."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sys
from types import MethodType
from unittest.mock import patch

import numpy as np
import torch

import audit233
import crossed
from crossed_graph import digest, write
import fold_scatter as scatter

front, frozen = scatter.front, scatter.frozen
fold, src = front.old, front.src
T, SEEDS = scatter.T, scatter.SEEDS
SPEC = frozen.HERE.parent/'tasks/00221-fold-depth.json'
CONTROL = {'DDDD':'Dense','FFFF':'Fold128'}
NEW = ('FFFD','DDDF','DFFF','FDFF','FFDF')
ALL = (*CONTROL,*NEW)
F228 = 'fb4411d088a10152a970659520d7613f72f4a3d54100bdbfd6c7c3866ff65489'


def install(model, arm):
    """Retain all projection hooks. Only select the existing attention function per layer."""
    if arm not in ALL:
        raise ValueError(arm)
    fold.install(model,'Fold128')
    for layer,kind in zip(model.layers,arm,strict=True):
        if kind=='D':
            layer.forward = MethodType(crossed.Layer.forward,layer)
    return model


@contextmanager
def trace(arm, length=T):
    """Observe actual calls. Ignore the short full attention inside Fold128's first block."""
    assert length>640
    dense, compressed, seen = crossed.attend, fold.attend, []
    def record_dense(z,kind,*a,**kw):
        if z.shape[1]==length:
            assert kind=='dense'
            seen.append(('D',None))
        return dense(z,kind,*a,**kw)
    def record_fold(z,prior,policy):
        assert z.shape[1]==length and policy=='Fold128'
        seen.append(('F',prior))
        return compressed(z,prior,policy)
    with patch.object(crossed,'attend',record_dense),patch.object(fold,'attend',record_fold):
        yield
    expected = [(a,w if a=='F' else None) for a,w in zip(arm,(1,1,1,4),strict=True)]
    assert len(seen)>0 and expected*(len(seen)//4)==seen


def slots(arm):
    return sum(T*(T+1)//2 if a=='D' else fold.cost(T,w,'Fold128')['slots']
               for a,w in zip(arm,(1,1,1,4),strict=True))


def coverage(rows):
    """Classify at the query used to predict the first byte of the second spelling."""
    result = []
    for r in rows:
        t = r['target']
        boundary = (t-1)//128*128-4*128
        first,last = r['first'],t-r['gap']-1
        assert last-first+1==len(r['pair'][0])
        where = 'local' if first>=boundary else 'singleton' if last>=boundary-128 else 'older'
        band = 'medium' if r['group']==2 else ('640' if r['gap']<768 else '768' if r['gap']<1024 else '1024')
        result.append(dict(first=first,last=last,target=t,page=r['page'],gap=r['gap'],
                           where=where,whole=first>=boundary-128,band=band))
    return result


def bind(cache, archive, previous, cases, pilot):
    assert frozen.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    assert digest(cases/'verified.json')==F228 and digest(previous/'verified.json')==scatter.F223
    saved,older = frozen.load(cases/'verified.json'),frozen.load(previous/'verified.json')
    assert saved['setup']==digest(cases/'setup.json') and digest(archive/'verified.json')==scatter.F157
    base = frozen.load(cases/'setup.json')
    assert base['code']==frozen.sources(*base['code'])
    assert base['f223']==scatter.F223 and base['f157']==scatter.F157
    assert base['gpu']==torch.cuda.get_device_name() and torch.get_float32_matmul_precision()=='highest'
    assert base['torch']==str(torch.__version__)
    scatter.require(base['observations'])
    stream = frozen.inputs(cache,archive,'report')
    rows = base['rows']
    pilots = base['pilot'] if pilot else []
    matrix = scatter.pack(rows+pilots,stream.tobytes(),base['selection']['shards'])
    ids,px = matrix[:256],matrix[256:]
    assert sha256(ids.numpy()).hexdigest()==base['stream']
    if pilot:
        assert len(pilots)==8 and sha256(px.numpy()).hexdigest()==base['pilot_stream']
    report = torch.tensor(stream[256*T:288*T+1],dtype=torch.long,device='cuda')
    groups = coverage(rows)
    audit233.check_groups(groups)
    code = {**base['code'],**frozen.sources('fold_depth','audit233')}
    info = dict(spec_sha256=digest(SPEC),f228=F228,f223=scatter.F223,f157=scatter.F157,
                code=code,stream=base['stream'],report=base['report'],weights=base['weights'],
                gpu=base['gpu'],torch=base['torch'],groups=groups)
    return info,(rows,ids),report,(pilots,px),saved['results'],older['records']


def evaluate(model,arm,cases,report,saved=None):
    install(model,arm)
    text = src.text_score(model,report,saved is not None)
    raw = scatter.score(model,*cases,independent=saved is not None)
    if saved is not None:
        for key in text:
            np.testing.assert_allclose(text[key],saved['text'][key],rtol=0,atol=1e-7)
        np.testing.assert_allclose(raw,saved['scores'],rtol=0,atol=1e-6)
        text,raw = saved['text'],saved['scores']
    return dict(**scatter.record(cases[0],raw),text=text,slots=slots(arm))


def decision(medium, far, reciprocal, deficit):
    assert deficit>0
    return 5*far>=4*deficit and 100*medium>-5*128 and 5*reciprocal<4*deficit


def synthetic():
    for args,want in [((-6,40,39,50),True),((0,36,0,46),False),
                      ((-7,37,0,46),False),((0,40,40,50),False),
                      ((0,-50,45,50),False),((0,37,36,46),True)]:
        assert decision(*args)==want


def preflight(archive,cases,report,pilots,saved,older,groups):
    controls,checks,refs = {},[],[]
    synthetic()
    for s in SEEDS:
        model = frozen.frozen(archive,int(s))
        controls[s] = {}
        for arm in ALL:
            install(model,arm)
            with trace(arm):
                checks.append(scatter.check_pilot(model,*pilots))
            if arm in CONTROL:
                k = CONTROL[arm]
                ref = np.asarray(saved[s][k]['scores'])
                val = controls[s][arm] = evaluate(model,arm,cases,report)
                raw = np.array(val['scores'])
                windows = np.asarray(val['text']['windows'])
                refs.append((int((src.pairs(raw)!=src.pairs(ref)).sum()),abs(raw-ref).max(),
                             abs(windows-older[s][k]['text']['windows']).max()))
                print('reference',s,arm,refs[-1],flush=True)
        del model
    wrong,scores,passages = np.asarray(refs).T
    gaps = [sum(r['band']==g for r in groups) for g in ('640','768','1024')]
    observations = [(0,1056),(0,256),(min(gaps),3),(wrong.sum(),1024),(scores.max(),4096),
                    (passages.max(),128),(0,56),(max(r['future'] for r in checks),14),
                    (min(r['visible'] for r in checks),14),(max(r['score'] for r in checks),448),(0,6)]
    obs = [dict(metric=g['metric'],group=g['group'],value=float(v),count=n)
           for g,(v,n) in zip(gates(),observations,strict=True)]
    return controls,obs


def gates():
    spec = frozen.load(SPEC)
    return spec['input']+spec['control']+spec['measurement']


def require(obs):
    for r,t in zip(obs,gates(),strict=True):
        assert (r['metric'],r['group'])==(t['metric'],t['group'])
        assert r['count']>=t['min_count'] and np.isfinite(r['value'])
        x,y=r['value'],t['limit']
        assert {'<=':x<=y,'>=':x>=y,'==':x==y}[t['op']], (r,t)


def details(rows,groups,records):
    base,full = records['FFFF'],records['DDDD']
    original = np.asarray(base['scores'])
    hits = {a:src.pairs(np.asarray(r['scores'])).astype(bool) for a,r in records.items()}
    lost = hits['DDDD'] & ~hits['FFFF']
    deficit = full['far']['both']-base['far']['both']
    draws = np.random.default_rng(233).integers(0,32,size=(5000,32))
    cells = {label:np.array([r[key]==label for r in groups])
             for key,labels in [('where',('singleton','older')),('band',('640','768','1024'))]
             for label in labels}
    report = {}
    for arm,row in records.items():
        paired = scatter.compare(rows,row['scores'],original)
        for g,part in scatter.GAPS.items():
            v = paired[g]
            del v['passed']  # F228's 80% of total count is a different criterion.
            v['recovered'] = int((lost & hits[arm])[part].sum())
            v['delta'] = v['won']-v['lost']
        losses = np.array(row['text']['windows'])-base['text']['windows']
        ci = np.percentile(losses[draws].mean(1),[2.5,97.5]).tolist()
        cells_seen = {key:dict(n=int(mask.sum()),wins=int((mask & hits[arm]).sum()),
                               recovered=int((mask & lost & hits[arm]).sum()))
                      for key,mask in cells.items()}
        report[arm] = dict(**paired,net=paired['far']['delta']/deficit,groups=cells_seen,
                           text_change=float(losses.mean()),text_ci=ci,
                           over_dense=row['text']['bpb']-full['text']['bpb'])
    last,early = report['FFFD'],report['DDDF']
    ok = decision(last['medium']['delta'],last['far']['delta'],early['far']['delta'],deficit)
    return dict(passed=ok,deficit=deficit,lost=int(lost[128:].sum()),arms=report)


@torch.inference_mode()
def main(mode,out,cache,archive,previous,cases):
    assert __debug__ and mode in ('preflight','run','verify')
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    info,names,report,pilots,ref,old = bind(cache,archive,previous,cases,mode=='preflight')
    path = out/'setup.json'
    with front.readers():
        if mode=='preflight':
            controls,obs = preflight(archive,names,report,pilots,ref,old,info['groups'])
            print('Setup',obs,flush=True)
            require(obs)
            write(path,dict(**info,controls=controls,observations=obs))
            return
        setup = frozen.load(path)
        assert all(v==setup[k] for k,v in info.items())
        require(setup['observations'])
        replay = mode=='verify'
        saved = frozen.load(out/'scores.json') if replay else None
        results,analysis = {},{}
        for s in SEEDS:
            model = frozen.frozen(archive,int(s))
            data = results[s] = {}
            for arm in ALL:
                if arm in CONTROL and not replay:
                    data[arm] = setup['controls'][s][arm]
                else:
                    prior = saved['results'][s][arm] if replay else None
                    data[arm] = evaluate(model,arm,names,report,prior)
                v = data[arm]
                if arm in CONTROL:
                    assert v==setup['controls'][s][arm]
                print(s,arm,v['medium']['both'],v['far']['both'],v['text']['bpb'],flush=True)
            analysis[s] = details(names[0],info['groups'],data)
            del model
    status = 'success' if all(a['passed'] for a in analysis.values()) else 'negative'
    final = dict(setup=digest(path),results=results,analysis=analysis,decision=status)
    if replay:
        assert final==saved
    write(out/('verified.json' if replay else 'scores.json'),final)
    print(mode,status,flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
