"""F180. Test live causal route sharing in four frozen language layers."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import attention_replay as replay
from attention_tiles import tiled
import search_groups as grouped
import search_reader as reader
import search_routes as audit
from crossed_graph import digest, write

SPEC = audit.HERE.parent/'tasks/00168-search-tiled.json'
PACKED = ('Tree32','Recent32','Time32','TimeRecent32')
ARMS = ('Full',*PACKED,'Tree1','Time1')
N,T = reader.N, reader.T


def predict(model, x, arm):
    if arm == 'Full':
        return reader.forward(model, x, 'Full')
    if arm == 'Tree1':
        return reader.forward(model, x, 'Mean+')
    if arm == 'Time1':
        return reader.forward(model, x, arm, attend=lambda z,_:grouped.second(z, 'Time', None))
    if arm not in PACKED:
        raise ValueError(arm)
    return reader.forward(model,x,arm,attend=lambda z,_:tiled(
        z,parts=8 if arm.startswith('Time') else 1,recent='Recent' in arm))


def check_numpy(z, arm):
    """Independently score four real queries per tile on each of four heads."""
    truth = predict_tile(z, arm).cpu().numpy().reshape(len(z),4,64)
    t = 7808
    pos = [t,t+1,t+16,t+31]
    errors = []
    for h in range(4):
        qkv = z[:,h].cpu().numpy()
        saved = []
        def choose(q, mem, beam):
            if mem.length == t+1:
                saved.extend(replay.descent(q,mem,beam,recent='Recent' in arm,
                                            parts=8 if arm.startswith('Time') else 1))
            return saved
        rec = replay.evaluate(qkv, pos, {'A':choose})['A']
        errors.extend(abs(truth[pos,h]-rec['output']).max(1).tolist())
    return errors


def predict_tile(z, arm):
    return tiled(z, parts=8 if arm.startswith('Time') else 1, recent='Recent' in arm)


def known(device):
    gen = torch.Generator(device=device).manual_seed(180)
    z = torch.randn(1024, 4, 3, 64, device=device, generator=gen)
    z[:,:,1] = z[:1,:,1].clone()
    q,k,v = z.transpose(0,1).unbind(2)
    ref = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)
    ref = ref[0].transpose(0,1).flatten(1)
    changed = z.clone()
    changed[0,:,1] = z[-1,:,0]*8
    a, b = [], []
    for name in PACKED:
        y = predict_tile(z,name)
        a.append(float((y-ref).abs().max()))
        # A damaged recent key must move the last output under every policy.
        changed[-2,:,1] = z[-1,:,0]*8
        b.append(float((predict_tile(changed,name)[-1]-y[-1]).abs().max()))
    return max(a), min(b)


def bind(cache,archive,old):
    assert audit.load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    assert '4090' in torch.cuda.get_device_name() and torch.get_float32_matmul_precision() == 'highest'
    result = audit.load(old/'verified.json')
    assert result['setup'] == digest(old/'setup.json')
    assert all(row['largest'] == 32 for row in result['decisions'].values())
    for name,sha in audit.load(old/'setup.json')['code'].items():
        assert digest(audit.HERE/(name+'.py')) == sha
    for case, row in result['cases'].items():
        assert row['sha']==digest(old/f'{case}.npy')
    raw = audit.inputs(cache,archive,'report')
    sample = raw[48*T:64*T+1]
    assert len(sample)==N*T+1
    assert np.array_equal(sample[1:].reshape(N,T),np.stack([raw[i*T+1:(i+1)*T+1] for i in range(48,64)]))
    meta = dict(spec_sha256=digest(SPEC), prior=digest(old/'verified.json'),
                report=audit.STREAM['report'], weights={str(k):v for k,v in audit.WEIGHTS.items()},
                torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                code=audit.sources('search_tiled','attention_tiles','attention_replay','search_groups',
                                   'search_reader','search_routes','search_tree','crossed','story_normalized'))
    return meta,torch.as_tensor(sample,device='cuda')


def setup(cache, archive):
    a,b = known('cuda')
    print('uniform', a, 'damaged', b, flush=True)
    x = torch.as_tensor(audit.inputs(cache,archive)[:T+1],device='cuda')
    past, future, full, numpy, readout = [], [], [], [], []
    edited = x[:-1].clone()
    edited[4133:-512] = (edited[4133:-512].long()+93)%256
    for seed in audit.WEIGHTS:
        model = audit.frozen(archive, seed)
        z = predict(model,x[:-1],'Full')
        full.append(float(reader.score(z,x[1:])[:,0].mean()))
        readout.append(reader.check_score(z,x[1:]))
        q,k,v,_ = list(audit.dense_heads(model,x[:-1]))[1]
        packed = torch.stack((q,k,v),2).transpose(0,1)
        for arm in PACKED:
            numpy.extend(check_numpy(packed,arm))
            y = predict(model,x[:-1],arm)
            y2 = predict(model,edited,arm)
            future.append(float((y[:4133]-y2[:4133]).abs().max()))
            past.append(float((y[-1]-y2[-1]).abs().max()))
            readout.append(reader.check_score(y,x[1:]))
            print(seed,arm,max(numpy),future[-1],past[-1],flush=True)
    spec = audit.load(SPEC)
    gates = spec['input']+spec['control']+spec['measurement']
    obs = [(0,4),(0,N*T),(max(full),T*2),(min(past),8),(a,4),(b,4),(max(numpy),len(numpy)),
           (max(future),8),(max(readout),len(readout)*T)]
    assert max(full)<1 and min(past)>.0001 and a<=1e-4 and b>.001
    assert max(numpy+future+readout)<=1e-4
    return dict(observations=[dict(metric=g['metric'],group=g['group'],count=n,value=v)
                              for g,(v,n) in zip(gates,obs,strict=True)])


def summary(arms):
    def gain(a,b):
        return reader.paired(np.array(arms[b]['rows'])[:,0]-np.array(arms[a]['rows'])[:,0], seed=180)
    tests = {}
    for m,c in (('Tree','Recent32'),('Time','TimeRecent32')):
        arm = m+'32'
        d = {n:gain(arm,n) for n in ('Full',m+'1',c)}
        d['pass'] = (d['Full']['gain'] >= -.05 and d[m+'1']['gain'] >= -.01 and
                     d[c]['gain'] >= .005 and d[c]['ci'][0] > 0)
        tests[m] = d
    return dict(arms=arms, tests=tests, extra_summaries=gain('Time32','Tree32'))


def measure(out, model, seed, arm, raw, verify):
    path = out/f'{seed}-{arm}.npy'
    if verify:
        data = np.load(path, allow_pickle=False)
        for j in [0, N-1]:
            x = raw[j*T:(j+1)*T+1]
            z = predict(model, x[:-1], arm)
            assert reader.check_score(z, x[1:]) < 1e-4
            np.testing.assert_array_equal(reader.score(z, x[1:]).cpu().numpy(), data[j])
        old = audit.load(out/'scores.json')['seeds'][str(seed)]['arms'][arm]
        assert digest(path) == old['sha']
        stats = {k: old[k] for k in ('seconds', 'peak_MiB')}
    else:
        reader.score(predict(model, raw[:T], arm), raw[1:T+1])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        scores = []
        for x in raw.unfold(0,T+1,T):
            scores.append(reader.score(predict(model,x[:-1],arm),x[1:]))
        torch.cuda.synchronize()
        stats = dict(seconds=time.monotonic()-start,peak_MiB=torch.cuda.max_memory_allocated()/2**20)
        data = torch.stack(scores).cpu().numpy()
        np.save(path,data)
    rec = dict(reader.describe(data),sha=digest(path),**stats)
    print(seed,arm,'loss, error, s, MiB',*(round(rec[k],6)
          for k in ('bpb','error','seconds','peak_MiB')),flush=True)
    return rec


@torch.inference_mode()
def main(mode,out,cache,archive,old):
    begin = time.monotonic()
    info, raw = bind(cache,archive,old)
    out.mkdir(parents=True, exist_ok=True)
    path = out/'setup.json'
    if mode == 'preflight':
        write(path,dict(info,**setup(cache,archive)))
        return
    assert mode in ('run','verify') and all(audit.load(path)[k]==v for k,v in info.items())
    records = {}
    for seed in audit.WEIGHTS:
        model = audit.frozen(archive,seed)
        arms = {m:measure(out,model,seed,m,raw,mode=='verify') for m in ARMS}
        records[str(seed)] = summary(arms)
        assert time.monotonic()-begin < 1500
    passes = max(sum(r['tests'][m]['pass'] for r in records.values()) for m in ('Tree','Time'))
    decision = ('negative','inconclusive','success')[passes]
    obj = dict(setup=digest(path),seeds=records,decision=decision)
    if mode == 'verify':
        assert obj==audit.load(out/'scores.json')
    write(out/('verified.json' if mode=='verify' else 'scores.json'),obj)
    print(mode, decision, round(time.monotonic()-begin,2),'s')


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
