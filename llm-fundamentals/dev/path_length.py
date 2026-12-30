"""F249. Extend open prompts without changing the name gap or the scored text."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import re
import sys
from unittest.mock import patch

import numpy as np
import torch

import audit230
import audit236
import audit244
from crossed_graph import digest,write
import path_combined as base
import path_precision as bf

frozen,scatter,shift,kernel = base.frozen,base.scatter,base.shift,bf.kernel
SPEC = frozen.HERE.parent/'tasks/00237-path-length.json'
F244 = '0c5197171c4d0b84218be027a1c8afc4e33e4d5153f90ec3bdfbc04e7a336957'
F245 = '675bf4843f0f22b8586191feacb276273740faaf4cf04ad85dcf27f6bb846e70'
SEEDS,ARMS,T = base.SEEDS,bf.ARMS,8192
LENGTHS = (T,T*2,T*4)


def selected(rows):
    """Use page labels alone. Keep index order after the stratified draw."""
    gen = np.random.default_rng(249)
    pages = np.array([r['page'] for r in rows])
    assert len(pages)==256 and np.all(np.unique(pages,return_counts=True)[1]==16)
    return sorted(int(j) for p in np.unique(pages)
                  for j in gen.choice(np.flatnonzero(pages==p),8,replace=False))


def extension(rows,ids,report,t):
    """Shifts include both versions of the earlier name and both candidate answers."""
    assert t in LENGTHS and ids.shape==(136,2,2,T)
    delta = t-T
    extra = report[512*T:920*T].reshape(len(rows),3*T)[:,3*T-delta:]
    add = torch.as_tensor(extra).view(len(rows),1,1,delta).expand(-1,2,2,-1)
    x = torch.cat((add,ids),dim=3)
    moved = []
    for r,prefix in zip(rows,extra,strict=True):
        words = re.findall(rb'\b\w+\b',prefix.tobytes().lower())
        counts = [words.count(name.lower().encode()) for name in r['pair']]
        moved.append(dict(r,first=r['first']+delta,target=r['target']+delta,
                          page=r['page']+delta//128,start=r['start']+delta,extra=counts))
    # Include one trailing label, even in the last of the 32 windows.
    passages = np.stack([report[i*T-delta:(i+1)*T+1] for i in range(456,488)])
    assert passages.shape==(32,t+1)
    return moved,x,torch.from_numpy(passages)


def widths(r):
    """Later positions sometimes expose exact keys for a previously pooled name."""
    w = len(r['pair'][0])
    values = []
    for q in range(r['target']-1,r['target']+w-1):
        a,l = bf.prev.previous.path.ranges(q)
        widths = audit236.check_cover(a,l,q)
        remote = audit230.ranges(q//128-4,'Recent')
        right = np.repeat(remote,np.array(remote)*128)
        np.testing.assert_array_equal(widths[:len(right)],right)
        assert (widths[len(right):]==1).all()
        used = widths[r['first']:r['first']+w]
        assert len(used)==w and min(used)>0
        values.extend(used.tolist())
    return values


def fixtures(cases,pilot,report):
    take = selected(cases[0])
    rows = [cases[0][j] for j in take]+pilot[0]
    ids = torch.cat((cases[1][take],pilot[1]))
    data,geometry = {},{}
    for t in LENGTHS:
        moved,x,y = data[t] = extension(rows,ids,report,t)
        ws = [widths(row) for row in moved]
        geometry[str(t)] = dict(widths=ws,extra=[r['extra'] for r in moved],
                                queries=[r['target']-1 for r in moved],
                                stream=sha256(x.numpy()).hexdigest(),text=sha256(y.numpy()).hexdigest())
    kept = [i for i in range(128) if all(min(g['widths'][i])>=2 for g in geometry.values())]
    assert all(min(w)>=2 for w in geometry[str(T)]['widths'])
    return dict(selected=take,geometry=geometry,pooled=kept),data


def bind(cache,archive,dense,recent,fast,search,hard,precision,combined):
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    args = base.bind(cache,archive,dense,recent,fast,search,hard)
    info,report,_,_,cases,pilot = args[:6]
    for path,sha,spec in ((combined,F245,base.SPEC),(precision,F244,bf.SPEC)):
        old,prior = base.adapt.tune.source(path,sha)
        assert old['spec_sha256']==digest(spec) and prior['decision']=='success'
        assert shift.admitted(frozen.load(spec),old['observations'])
        assert frozen.sources(*old['code'])==old['code']
        if path==combined:
            assert all(old[k]==v for k,v in info.items())
            controls = {s:prior['results'][s]['records']['Dense']['text']['bpb'] for s in SEEDS}
        else:
            assert prior['paths'] and old['torch']==info['torch'] and old['triton']==info['triton']
            info['code'].update(old['code'])
    desc,data = fixtures(cases,pilot,report)
    info['code'].update(frozen.sources('path_length','audit249','test_path_length'))
    info.update(spec_sha256=digest(SPEC),f244=F244,f245=F245,controls=controls,**desc)
    return info,data,report


def input_checks(data,report):
    checks = defaultdict(list)
    checks['layout'] = list(audit244.layouts())
    rows,ids,_ = data[T]
    for r in rows[:128]:
        good,bad,fixed = base.transfer.deep.names.probe.controls([r])
        checks['oracle'].append(int((good['both'],bad['reversed'],fixed['both'])!=(1,1,0)))
    for t,(moved,x,y) in data.items():
        for i,r in enumerate(moved):
            a,b = r['first'],r['target']
            w = len(r['pair'][0])
            end = (515+3*i)*T
            expected = report[end-(t-T):end].tobytes()
            assert b-a-w==rows[i]['gap'] and 800<=r['gap']<=1279
            assert divmod(b-1,128)==(r['page'],r['offset'])
            assert b==rows[i]['target']+t-T
            assert torch.equal(x[i,:,:,-T:],ids[i])
            for j,name in enumerate(r['pair']):
                for k,answer in enumerate(r['pair']):
                    raw = x[i,j,k].numpy().tobytes()
                    assert raw[:t-T]==expected and raw[a:a+w]==name.encode()
                    assert raw[b:b+w]==answer.encode() and not any(raw[b+w:])
            checks['inputs'].append(0)
        for j,p in enumerate(y.numpy(),456):
            assert np.array_equal(p,report[(j+1)*T-t:(j+1)*T+1])
            checks['targets'].append(int(not np.array_equal(p[-T:],report[j*T+1:(j+1)*T+1])))
    return checks


def install(model,weights,arm,trace=None):
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    model.load_state_dict(weights['Dense' if arm=='Dense' else 'Recent'],strict=True)
    kernel.install(model,arm,trace)


def direct(z,y,prior,trace,probes):
    """Use F244's independent expanded cover at this prompt's actual heap offset."""
    t = len(z)
    heap = audit244.materialize(z)
    q = z[probes,:,0].cpu().double().numpy()
    pred = y[probes].cpu().double().numpy()
    ref = np.zeros_like(pred)
    with patch.object(audit244,'T',t):
        for i,pos in enumerate(probes):
            for h in range(4):
                path = trace[pos,h] if trace is not None else None
                ids,width = audit244.cover(pos,prior,path)
                kv = heap[ids,h].astype(np.float64)
                s = kv[:,0]@q[i,h]/8+np.log(width)
                w = np.exp(s-s.max())
                ref[i,h] = w@kv[:,1]/w.sum()
    return float(np.linalg.norm(pred-ref)/np.linalg.norm(ref))


def pilot_check(model,weights,arm,rows,ids,checks):
    x = ids[:,0,0].long().cuda()
    t = x.shape[1]
    qkv,heads,trace,hooks = [],[],{},[]
    install(model,weights,arm,trace)
    for block in model.layers:
        hooks.append(block.qkv.register_forward_hook(
            lambda l,args,z:qkv.append(z.unflatten(-1,(4,3,64)))))
        hooks.append(block.out.register_forward_pre_hook(
            lambda l,args:heads.append(args[0].unflatten(-1,(4,64)))))
    try:
        with kernel.precision():
            c = torch.backends.cuda
            assert c.flash_sdp_enabled() and not c.math_sdp_enabled()
            assert not c.mem_efficient_sdp_enabled() and not c.cudnn_sdp_enabled()
            y = model(x)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(qkv)==len(heads)==4 and torch.isfinite(y).all()
    assert all(v.dtype==torch.bfloat16 for v in [*qkv,*heads,y])
    checks['precision'].append(0)
    paths = None
    if arm=='Key4':
        plain = kernel.attend(qkv[-1],4)
        checks['damage'].append((heads[-1].flatten(-2).float()-plain.float()).abs().max().item())
        paths = trace['paths'][:,:4].cpu().numpy()
    probes = [rows[0]['target']-1,rows[0]['target'],t-129,t-128,t-1]
    for i in range(4):
        prior = None if arm=='Dense' else 4 if i==3 else 1
        checks['rms'].append(direct(qkv[i][0],heads[i][0],prior,paths if i==3 else None,probes))
    kernel.install(model,arm)
    end = min(r['target'] for r in rows)
    edited = x.clone()
    edited[:,end:] = (x[:,end:]+37)%256
    with kernel.precision():
        diff = (model(edited).float()-y.float()).abs()
    checks['future'].append(diff[:,:end].max().item())
    checks['visible'].append(diff[:,end:].max().item())


def name_scores(model,rows,ids,replay):
    result = []
    for j in range(0,len(rows),2):
        chunk = rows[j:j+2]
        x = ids[j:j+2].flatten(0,2).long().cuda()
        z = model(x)
        if replay:
            bi,pi,_,_ = bf.prev.previous.requests(chunk)
            values = bf.prev.previous.reduce_scores(z[bi,pi],x[bi,np.asarray(pi)+1],bi,len(chunk),True)
        else:
            # Teacher force the entire candidate, gathering each byte one position earlier.
            start = torch.tensor([r['target'] for r in chunk],device=x.device).repeat_interleave(4)
            width = torch.tensor([len(r['pair'][0]) for r in chunk],device=x.device).repeat_interleave(4)
            offset = torch.arange(4,device=x.device)
            pos = start[:,None]+offset
            ix = torch.arange(len(x),device=x.device)[:,None]
            logp = z[ix,pos-1].double().log_softmax(-1)
            ll = logp.gather(-1,x[ix,pos,None]).squeeze(-1)
            values = ll.masked_fill(offset>=width[:,None],0).sum(-1).view(-1,2,2).cpu().numpy()/np.log(2.)
        result.append(values)
    return np.concatenate(result)


def loss(model,passages,replay):
    costs = []
    for p in passages.split(2):
        p = p.long().cuda()
        z = model(p[:,:-1].contiguous())[:,-T:].double()
        y = p[:,-T:]
        if replay:
            bits = torch.logsumexp(z,-1)-z.gather(-1,y[...,None]).squeeze(-1)
        else:
            bits = torch.nn.functional.cross_entropy(z.transpose(1,2),y,reduction='none')
        costs.append(bits.mean(1)/np.log(2.))
    return torch.cat(costs).cpu().numpy()


def score(model,weights,arm,data,pooled,prior=None):
    rows,ids,passages = data
    rows = rows[:128]
    install(model,weights,arm)
    with kernel.precision():
        raw = name_scores(model,rows,ids[:128],prior is not None)
        bpb = loss(model,passages,prior is not None)
    assert raw.shape==(128,2,2) and bpb.shape==(32,)
    assert np.isfinite(raw).all() and np.isfinite(bpb).all()
    if prior is not None:
        np.testing.assert_allclose(raw,prior['scores'],rtol=0,atol=1e-6)
        np.testing.assert_allclose(bpb,prior['windows'],rtol=0,atol=1e-8)
        raw,bpb = np.asarray(prior['scores']),np.asarray(prior['windows'])
    return dict(**scatter.group(rows,raw),scores=raw.tolist(),windows=bpb.tolist(),bpb=float(bpb.mean()),
                pooled=scatter.group([rows[i] for i in pooled],raw[pooled]))


def preflight(archive,dense,recent,data,report,info):
    checks = input_checks(data,report)
    control = {}
    for s in SEEDS:
        model = frozen.frozen(archive,int(s))
        weights = base.checkpoints(s,dense,recent)
        for t,(rows,x,_) in data.items():
            for a in ARMS:
                pilot_check(model,weights,a,rows[128:],x[128:],checks)
            print(s,t,'pilot maximum relative RMS',max(checks['rms']),flush=True)
        row = control[s] = score(model,weights,'Dense',data[T],info['pooled'])
        checks['dense'].append(row['both'])
        checks['median'].append(row['median'])
        checks['bpb'].append(abs(row['bpb']-info['controls'][s]))
        print(s,'8K Dense',row['both'],row['median'],row['bpb'],flush=True)
        del model
    return shift.observations(frozen.load(SPEC),checks),control


def eligible(native):
    return all(native[s]['both']>=64 and native[s]['median']>0 for s in SEEDS)


def compare(current,reference,indices=None):
    ix = np.arange(128) if indices is None else np.asarray(indices)
    draws = np.random.default_rng(249).integers(0,len(ix),(5000,len(ix)))
    pair = shift.paired(np.asarray(current['scores'])[ix],np.asarray(reference['scores'])[ix],draws)
    if indices is not None:
        return pair
    win = np.random.default_rng(249).integers(0,32,(5000,32))
    delta = np.subtract(current['windows'],reference['windows'])
    return dict(pair=pair,bpb=float(delta.mean()),
                ci=np.percentile(delta[win].mean(1),[2.5,97.5]).tolist())


def analyze(rec,pooled):
    k,d = rec['Key4'],rec['Dense']
    comp = {a:compare(k,rec[a]) for a in ('Dense','Recent')}
    gain = comp['Recent']['pair']
    passed = base.thresholds(k['both'],d['both'],k['median'],gain['gain'],gain['ci'][0],comp['Dense']['bpb'])
    return dict(vs=comp,pooled_vs_recent=compare(k,rec['Recent'],pooled),
                conditions=passed,passed=all(passed.values()))


def evaluate(archive,dense,recent,data,pooled,control,past):
    results = {}
    complete = positive = True
    for t,streams in data.items():
        old = None if past is None else past['results'][str(t)]['readers']
        native = {}
        for s in SEEDS:
            if t==T and old is None:
                row = control[s]
            else:
                m = frozen.frozen(archive,int(s))
                row = score(m,base.checkpoints(s,dense,recent),'Dense',streams,pooled,
                            old[s]['Dense'] if old is not None else None)
                del m
            print(t,s,'Dense',row['both'],row['median'],row['bpb'],flush=True)
            native[s] = row
        result = results[str(t)] = dict(eligible=eligible(native),readers={})
        complete &= result['eligible']
        if t==T:
            assert native==control and result['eligible']
        for s in SEEDS:
            rec = result['readers'][s] = dict(Dense=native[s])
            if result['eligible']:
                m = frozen.frozen(archive,int(s))
                w = base.checkpoints(s,dense,recent)
                for a in ('Recent','Key4'):
                    row = rec[a] = score(m,w,a,streams,pooled,old[s][a] if old is not None else None)
                    print(t,s,a,row['both'],row['median'],row['bpb'],flush=True)
                del m
                stats = analyze(rec,pooled)
                result.setdefault('tests',{})[s] = stats
                positive &= stats['passed']
            if t>T:
                earlier = results[str(T)]['readers'][s]
                result.setdefault('vs8k',{})[s] = {a:compare(r,earlier[a]) for a,r in rec.items()}
    return dict(results=results,decision='negative' if not positive else 'success' if complete else 'inconclusive')


@torch.inference_mode()
def main(mode,out,cache,archive,dense,recent,*inputs):
    assert __debug__ and mode in ('preflight','run','verify')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    info,data,report = bind(cache,archive,dense,recent,*inputs)
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name()==info['gpu']
    assert torch.get_float32_matmul_precision()=='highest'
    assert torch.cuda.is_bf16_supported() and torch.backends.cuda.is_flash_attention_available()
    info.update(uuid=str(torch.cuda.get_device_properties(0).uuid))
    out.mkdir(exist_ok=True,parents=True)
    setup,check = out/'setup.json',out/'dense.json'
    spec = frozen.load(SPEC)
    if mode=='preflight':
        obs,control = preflight(archive,dense,recent,data,report,info)
        write(check,control)
        write(setup,dict(**info,observations=obs,dense=digest(check)))
        print('Checks',obs,flush=True)
        assert shift.admitted(spec,obs)
        return
    saved = frozen.load(setup)
    assert all(saved[k]==v for k,v in info.items()) and saved['dense']==digest(check)
    assert shift.admitted(spec,saved['observations'])
    earlier = frozen.load(out/'scores.json') if mode=='verify' else None
    result = evaluate(archive,dense,recent,data,info['pooled'],frozen.load(check),earlier)
    result['setup'] = digest(setup)
    if earlier:
        assert earlier==result
    write(out/('verified.json' if earlier else 'scores.json'),result)
    print(mode,result['decision'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
