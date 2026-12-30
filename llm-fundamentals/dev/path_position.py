"""F252. Choose one effective positional rule on separate Dense pilots, then lock it."""
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

import crossed
from crossed_graph import digest,write
import path_length as previous

SPEC = previous.frozen.HERE.parent/'tasks/00240-path-position.json'
F249 = 'f7d978d5bb8087597440f416a630b934b6887aba282df73f7e44c94f3c337acd'
frozen,shift = previous.frozen,previous.shift
T,SEEDS = previous.T,previous.SEEDS
LONG = previous.LENGTHS[1:]
RULES = ('Selective','Wrap','Uniform')
W = 256


def table(t,rule,device):
    """Capacity t is fixed in advance. No addresses in the tree or the input change."""
    if t not in previous.LENGTHS or rule not in ('Native',*RULES):
        raise ValueError((t,rule))
    if rule=='Native' or t==T:
        return crossed.sinusoid(W,device)[:t]
    if rule=='Wrap':
        return crossed.sinusoid(W,device)[:T].repeat(t//T,1)
    i = torch.arange(t,device=device,dtype=torch.float32)
    f = 10000**(-torch.arange(0,W,2,device=device,dtype=torch.float32)/W)
    if rule=='Selective':
        a = (torch.log2((2*torch.pi/512)/f)/3).clamp(0.,1.)
        f = f/(t/T)**a
    else:
        f = f/(t/T)
    phase = i[:,None]*f
    return .015*torch.stack((phase.sin(),phase.cos()),-1).flatten(1)


def formula(t,rule,codes):
    """Independent double precision reference at boundaries, interior and final positions."""
    positions = np.unique(np.r_[np.linspace(0,t-1,257).astype(int),
                                 [T-1,T,2*T-1,t-T,t-1]])
    assert positions.min()==0 and positions.max()==t-1
    periods = 2*np.pi*np.power(10.,np.arange(128)/32.)
    if rule=='Selective':
        frac = np.interp(np.log(periods),np.log([512,4096]),[0.,1.])
        periods *= np.exp(frac*np.log(t/T))
    elif rule=='Uniform':
        periods *= t/T
    pos = positions%T if rule=='Wrap' else positions
    phases = 2*np.pi*pos[:,None]/periods
    ref = .015*np.stack((np.sin(phases),np.cos(phases)),axis=2).reshape(len(pos),W)
    return float(np.max(np.abs(ref-codes[positions].cpu().numpy())))


@contextmanager
def using(codes):
    """Replace only the table called by crossed.Reader.forward, with a dispatch check."""
    calls = 0
    def sinusoid(width,device):
        nonlocal calls
        assert width==W and codes.shape[1]==W and codes.device==device
        calls += 1
        return codes
    with patch.object(crossed,'sinusoid',sinusoid):
        yield
    assert calls>0


def passages(report,t):
    assert t in previous.LENGTHS
    # The final row of each of eight separate 32K blocks supplies the labels.
    end = [T*(924+4*i) for i in range(8)]
    rows = np.stack([report[j-t:j+1] for j in end])
    assert rows.shape==(8,t+1)
    assert all(np.array_equal(x[-T:],report[j-T+1:j+1]) for x,j in zip(rows,end,strict=True))
    return torch.from_numpy(rows)


def bind(cache,archive,dense,recent,*inputs):
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    info,data,report = previous.bind(cache,archive,dense,recent,*inputs[:-1])
    old,ref = previous.base.adapt.tune.source(inputs[-1],F249)
    assert all(old[k]==v for k,v in info.items())
    assert shift.admitted(frozen.load(previous.SPEC),old['observations'])
    assert ref['decision']=='inconclusive'
    assert ref['results'][str(T)]['eligible']
    assert not any(ref['results'][str(t)]['eligible'] for t in LONG)
    info['code'].update(frozen.sources('path_position','audit252','test_path_position'))
    info.update(spec_sha256=digest(SPEC),f249=F249,
                pilot_text={str(t):sha256(passages(report,t).numpy()).hexdigest() for t in data})
    return info,data,report,ref['results']


def pilot(m,data,report,t,codes):
    rows,x,_ = data[t]
    with using(codes),previous.kernel.precision():
        raw = previous.name_scores(m,rows[128:],x[128:],False)
        bits = previous.loss(m,passages(report,t),False)
    assert raw.shape==(8,2,2) and bits.shape==(8,)
    return dict(**previous.scatter.group(rows[128:],raw),scores=raw.tolist(),
                windows=bits.tolist(),bpb=float(bits.mean()))


def diagnostic(archive,dense,recent,data,report):
    trials = {}
    for s in SEEDS:
        m = frozen.frozen(archive,int(s))
        previous.install(m,previous.base.checkpoints(s,dense,recent),'Dense')
        results = trials[s] = {}
        for t in previous.LENGTHS:
            group = results[str(t)] = {}
            for rule in ('Native',*RULES) if t>T else ('Native',):
                codes = table(t,rule,'cuda')
                row = group[rule] = pilot(m,data,report,t,codes)
                if rule=='Native' and t>T:
                    group['Offset'] = pilot(m,data,report,T,codes[-T:])
            print('Pilot',s,t,{a:(r['both'],round(r['median'],3),round(r['bpb'],4))
                               for a,r in group.items()},flush=True)
        del m
    return trials


def viable(r):
    return r['both']>=2 and r['median']>0 and r['bpb']<=1


def selection(trials):
    def rank(rule):
        part = [trials[s][str(t)][rule] for s in SEEDS for t in LONG]
        if not all(map(viable,part)):
            return None
        hits = [r['both'] for r in part]
        return (-min(hits),-sum(hits),sum(r['bpb'] for r in part),RULES.index(rule))
    legal = [rule for rule in RULES if rank(rule) is not None]
    return min(legal,key=rank,default=None)


def preflight(out,archive,dense,recent,data,report):
    checks = defaultdict(list)
    streams = previous.input_checks(data,report)
    for key in ('inputs','targets'):
        checks[key] = streams[key]
    for rule in ('Native',*RULES):
        codes = table(T,rule,'cuda')
        checks['identity'].append(int(not torch.equal(codes,crossed.sinusoid(W,'cuda')[:T])))
        for t in LONG:
            checks['formula'].append(formula(t,rule,table(t,rule,'cuda')))
    trials = diagnostic(archive,dense,recent,data,report)
    choice = selection(trials)
    write(out/'pilots.json',dict(choice=choice,trials=trials))
    print('Selected',choice,flush=True)
    if choice is None:
        raise RuntimeError('No position rule passed all Dense pilot gates')
    for s in SEEDS:
        m = frozen.frozen(archive,int(s))
        weights = previous.base.checkpoints(s,dense,recent)
        for t in previous.LENGTHS:
            r = trials[s][str(t)]['Native' if t==T else choice]
            checks['wins'].append(r['both'])
            checks['median'].append(r['median'])
            checks['bpb'].append(r['bpb'])
            if t>T:
                rows,x,_ = data[t]
                with using(table(t,choice,'cuda')):
                    for arm in previous.ARMS:
                        previous.pilot_check(m,weights,arm,rows[128:],x[128:],checks)
        del m
    return choice,shift.observations(frozen.load(SPEC),checks)


def qualified(native,ref):
    return previous.eligible(native) and all(native[s]['bpb']<=ref[s]['Dense']['bpb']+.05 for s in SEEDS)


def evaluate(archive,dense,recent,data,pooled,control,choice,past):
    baselines = control[str(T)]['readers']
    results = {}
    complete = positive = True
    for t in LONG:
        codes = table(t,choice,'cuda')
        old = None if past is None else past['results'][str(t)]['readers']
        def measure(s,arm):
            m = frozen.frozen(archive,int(s))
            w = previous.base.checkpoints(s,dense,recent)
            with using(codes):
                row = previous.score(m,w,arm,data[t],pooled,old[s][arm] if old else None)
            print(t,s,arm,row['both'],row['median'],row['bpb'],flush=True)
            return row
        native = {s:measure(s,'Dense') for s in SEEDS}
        ok = qualified(native,baselines)
        result = results[str(t)] = dict(eligible=ok,readers={},vs8k={},vs_native={})
        complete &= ok
        for s in SEEDS:
            rec = result['readers'][s] = dict(Dense=native[s])
            if ok:
                for arm in ('Recent','Key4'):
                    rec[arm] = measure(s,arm)
                stats = previous.analyze(rec,pooled)
                result.setdefault('tests',{})[s] = stats
                positive &= stats['passed']
            original = control[str(t)]['readers'][s]['Dense']
            result['vs_native'][s] = previous.compare(native[s],original)
            result['vs8k'][s] = {a:previous.compare(r,baselines[s][a]) for a,r in rec.items()}
    return dict(choice=choice,results=results,
                decision='negative' if not positive else 'success' if complete else 'inconclusive')


@torch.inference_mode()
def main(mode,out,cache,archive,dense,recent,*inputs):
    assert __debug__ and mode in ('preflight','run','verify')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    info,data,report,ref = bind(cache,archive,dense,recent,*inputs)
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name()==info['gpu']
    assert torch.get_float32_matmul_precision()=='highest'
    assert torch.cuda.is_bf16_supported() and torch.backends.cuda.is_flash_attention_available()
    info.update(uuid=str(torch.cuda.get_device_properties(0).uuid))
    out.mkdir(exist_ok=True,parents=True)
    setup,check = out/'setup.json',out/'pilots.json'
    spec = frozen.load(SPEC)
    if mode=='preflight':
        choice,obs = preflight(out,archive,dense,recent,data,report)
        write(out/'native.json',frozen.load(inputs[-1]/'verified.json'))
        assert digest(out/'native.json')==F249
        write(setup,dict(**info,choice=choice,observations=obs,pilots=digest(check)))
        print('Checks',obs,flush=True)
        assert shift.admitted(spec,obs)
        return
    saved = frozen.load(setup)
    assert all(saved[k]==v for k,v in info.items()) and saved['pilots']==digest(check)
    assert shift.admitted(spec,saved['observations'])
    pilots = frozen.load(check)
    assert saved['choice']==pilots['choice']==selection(pilots['trials'])
    earlier = frozen.load(out/'scores.json') if mode=='verify' else None
    result = evaluate(archive,dense,recent,data,info['pooled'],ref,saved['choice'],earlier)
    result['setup'] = digest(setup)
    if earlier is not None:
        assert earlier==result
    write(out/('verified.json' if earlier else 'scores.json'),result)
    print(mode,result['decision'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
