"""F220. Frozen Wide4 with count-weighted age bands or matched uniform groups."""
from functools import lru_cache
from pathlib import Path
import sys
import time
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F

import crossed
from crossed_graph import digest, write
import local_span
import offset_attention as offset
import remote_votes as previous

src,names,frozen = previous.src,previous.names,previous.frozen
SPEC = frozen.HERE.parent/'tasks/00208-fold-votes.json'
F189 = '70a7062065066c8265d8b915353923160c4c72019e5ad810409ee3e7542221ab'
F212 = '6ccf7e592defb252f45d6b10750ed822eac521bafe3ee74842e9d5fbc16fef86'
F215 = '016f9e3f7a672a0ac1ed4867891297bd0cfc7fe62d8ec355981546b1353c7cd8'
B,D = crossed.BLOCK,crossed.HEAD
WIDTHS = (8,32,64)
ARMS = tuple(f'{kind}{width}' for width in WIDTHS for kind in ('Fold','Uniform'))+('Unit32',)
TIMED = ('Dense','Fold32','Uniform32','Unit32','Fold8','Uniform8','Fold64','Uniform64','MeanMass')
ROTATED = TIMED[4:]+TIMED[:4]
ORDERS = (TIMED,TIMED[::-1],ROTATED,ROTATED[::-1])


def rule(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    width = next(s for s in WIDTHS if arm.endswith(str(s)))
    return width,arm.startswith('Uniform'),arm!='Unit32'


def shape(t,prior):
    if type(t) is not int or t<=0 or t%B or type(prior) is not int or prior not in (1,4):
        raise ValueError('expected complete 128-byte blocks and Wide4 priors')
    first = min(t,(prior+1)*B)
    return first,(t-first)//B


def boundaries(blocks,arm):
    """Chronological partition of exactly the excluded prefix, in original tokens."""
    k,uniform,_ = rule(arm)
    if type(blocks) is not int or blocks<0:
        raise ValueError(blocks)
    c = B*blocks
    if c==0:
        return [0]
    spans = []
    end,step = c,B
    while end:
        begin = max(0,end-step)
        spans.append((begin,end,min(end-begin,k)))
        end,step = begin,step*2
    if uniform:
        spans = [(0,c,sum(n for _,_,n in spans))]
    return [0]+[a+(b-a)*j//n for a,b,n in reversed(spans) for j in range(1,n+1)]


def schedule(n,arm):
    """Pad with repeated endpoints. Such columns have zero width and a -inf bias."""
    cols = len(boundaries(n,arm))-1
    edges = np.empty((n,cols+1),np.int32)
    for j in range(n):
        ids = boundaries(j+1,arm)
        edges[j,:len(ids)] = ids
        edges[j,len(ids):] = ids[-1]
    return edges


@lru_cache(maxsize=2)
@torch.inference_mode(False)
def geometry(n,first,arm,dtype,device):
    """One cached layout for each of the two priors, independent of batch, heads and input."""
    edges = schedule(n,arm)
    counts = np.diff(edges,axis=1)
    valid = counts>0
    inverse = np.zeros_like(counts,dtype=np.float64)
    inverse[valid] = 1./counts[valid]
    logs = np.full_like(inverse,-np.inf)
    logs[valid] = np.log(counts[valid]) if rule(arm)[2] else 0.
    # Inclusive prefix, with the initial zero supplied after gather.
    indices = torch.as_tensor(np.maximum(edges-1,0).ravel(),device=device)
    weights = torch.as_tensor(inverse,dtype=dtype,device=device)
    width = counts.shape[1]
    bias = torch.zeros((n,1,B,width+first),dtype=dtype,device=device)
    bias[...,:width] = torch.as_tensor(logs,dtype=dtype,device=device)[:,None,None,:]
    bias[...,-B:] = bias.new_full((B,B),-torch.inf).triu_(1)
    return indices,weights,bias


def gather(kv,indices,inverse):
    """Inclusive two-stage scan, then one endpoint gather for every window."""
    n,cols = inverse.shape
    # Parallel scans inside blocks. The shorter prefix over block totals
    # supplies the carry, keeping every total independent of later tokens.
    sums = kv[:n*B].reshape(n,B,*kv.shape[1:]).cumsum(1)
    if n>1:
        carry = sums[:-1,-1].cumsum(0)
        sums[1:].add_(carry[:,None])
    ends = sums.flatten(0,1).index_select(0,indices).view(n,cols+1,*kv.shape[1:])
    ends[:,0].zero_()
    return (ends[:,1:]-ends[:,:-1]).mul_(inverse[:,:,None,None,None])


def attend(qkv,prior,arm):
    """FP32 frozen forward or FP64 reference. Two SDPA calls for a long sequence."""
    z = offset._shape(qkv)
    if z.dtype not in (torch.float32,torch.float64) or arm not in ARMS:
        raise ValueError('expected FP32 or FP64 and a registered fold policy')
    b,t,h,_,d = z.shape
    first,n = shape(t,prior)
    early = crossed.attend(z[:,:first],'dense')
    if not n:
        return early
    ids,inv,bias = geometry(n,first,arm,z.dtype,z.device)
    # Fold batch rows into the head dimension. Only the mask is broadcast.
    x = z.transpose(0,1).reshape(t,b*h,3,d)
    kv = x[:,:,1:]
    remote = gather(kv,ids,inv)
    local = kv[B:].unfold(0,first,B).movedim(-1,1)
    k,v = torch.cat((remote,local),1).transpose(1,2).unbind(3)
    q = x[first:,:,0].reshape(n,B,b*h,d).transpose(1,2)
    y = F.scaled_dot_product_attention(q,k,v,attn_mask=bias)
    late = y.transpose(1,2).reshape(n*B,b,h*d).transpose(0,1)
    return torch.cat((early,late),1)


def layer(self,x,kind):
    assert kind=='dense'
    z = self.qkv(self.norm1(x))
    x = x+self.out(attend(z,self.fold_prior,self.fold_arm))
    return x+self.down(F.gelu(self.up(self.norm2(x)),approximate='tanh'))


def install(m,arm):
    if arm in ('Dense','MeanMass','Wide4'):
        return previous.install(m,arm)
    assert m.kind=='dense' and len(m.layers)==4 and arm in ARMS
    for block,prior in zip(m.layers,offset.WIDE,strict=True):
        block.fold_prior,block.fold_arm = prior,arm
        block.forward = MethodType(layer,block)
    return m


def cost(t,w,arm):
    """One layer and head, except static layout bytes shared by all batch rows and heads."""
    first,n = shape(t,w)
    counts = np.diff(schedule(n,arm),axis=-1)
    live,allocated = int(np.count_nonzero(counts)),counts.size
    local = local_span.cost(t,w)['causal_slots']
    slots = local+live*B
    packed = n*first+allocated
    scan = n*(B-1)+max(0,n-2)+max(0,n-1)*B
    return dict(local=local,groups=live,padded=allocated-live,slots=slots,
                rectangles=first**2+packed*B,slot_macs=slots*2*D,
                prefix_rows=n*B,scan_adds=scan*2*D,endpoints=allocated+n,
                subtractions=allocated*2*D,scalings=allocated*2*D,
                packed_bytes=packed*2*D*4,scan_bytes=n*B*2*D*4,
                bias_bytes=packed*B*4,index_bytes=(2*allocated+n)*4)


def work(t,arm):
    one,four = (cost(t,p,arm) for p in (1,4))
    totals = {k:3*one[k]+four[k] for k in one if k not in ('bias_bytes','index_bytes')}
    shared = sum(v[k] for k in ('bias_bytes','index_bytes') for v in (one,four))
    return dict(one=one,four=four,total=totals,static_bytes=shared,dense=2*t*(t+1))


def direct_row(z,prior,arm,i):
    """Rebuild one query from original rows and FP64 group sums, without prefix differences."""
    t,h,_,d = z.shape
    assert 0<=i<t
    c = max(0,(i//128-prior)*128)
    exact = z[c:i+1,:,1:].astype(np.float64)
    weights = np.ones(len(exact))
    if c:
        # Compute band membership by absolute distance to the last exact boundary.
        k,uniform,mass = rule(arm)
        ages = np.floor(np.log2(1+np.arange(c-1,-1,-1)//128)).astype(int)
        spans = np.bincount(ages)[::-1].tolist()
        pieces = [(c,k*len(spans))] if uniform else [(length,k) for length in spans]
        edges = [0]
        for length,count in pieces:
            start = edges[-1]
            edges.extend(start+int(j)*int(length)//count for j in range(1,count+1))
        sizes = np.diff(edges)
        means = np.add.reduceat(z[:c,:,1:],edges[:-1],axis=0,dtype=np.float64)
        means /= sizes[:,None,None,None]
        exact = np.concatenate([means,exact])
        weights = np.r_[sizes if mass else np.ones(len(sizes)),weights]
    score = np.einsum('hd,thd->th',z[i,:,0].astype(float),exact[:,:,0])/np.sqrt(d)
    p = np.exp(score-score.max(axis=0))*weights[:,None]
    return np.einsum('th,thd->hd',p/p.sum(0),exact[:,:,1]).reshape(h*d)


def check_layout(t,w,arm):
    """Independent constraints on the padded rectangle, including cutoff and mass."""
    k,uniform,mass = rule(arm)
    first,n = shape(t,w)
    if not n:
        return
    ids,inv,bias = geometry(n,first,arm,torch.float32,torch.device('cpu'))
    ends = ids.view(n,-1).numpy()[:,1:]+1
    for j,edges in enumerate(ends,1):
        c = j*B
        count = k*j.bit_length()
        assert count<=c and edges[count-1]==c and (edges[count:]==c).all()
        widths = np.diff(np.r_[0,edges[:count]])
        assert (widths>0).all() and widths.sum()==c
        if uniform:
            assert widths.max()-widths.min()<=1
        else:
            # Inspect from newest to oldest, using full bands and a clipped oldest one.
            for level,band in enumerate(widths[::-1].reshape(-1,k)):
                assert (band*k==B*min(2**level,j+1-2**level)).all()
        np.testing.assert_allclose(inv[j-1,:count],1./widths,atol=1e-7,rtol=0)
        observed = bias[j-1,0,0,:len(edges)].numpy()
        np.testing.assert_allclose(observed[:count],np.log(widths.astype(float)) if mass else 0.,atol=1e-6)
        assert np.isneginf(observed[count:]).all()


def historical(path,expected):
    assert digest(path/'verified.json')==expected
    evidence = frozen.load(path/'verified.json')
    assert digest(path/'setup.json')==evidence['setup']
    setup = frozen.load(path/'setup.json')
    assert setup['code']==frozen.sources(*setup['code'])
    return setup,evidence


def references(votes,transfer,retry):
    """Archived quality references only. Cross-study timings are deliberately excluded."""
    weights,study = historical(votes,F215)
    old,search = historical(transfer,F189)
    info,paired = historical(retry,F212)
    assert weights['weights']==old['weights']==info['weights']
    assert weights['report']==old['inputs']['report']==info['report']
    assert weights['inputs']==info['inputs']==names.INPUT
    output = {}
    gap = 0.
    for seed in names.SEEDS:
        s = str(seed)
        source = study['records'][s]
        result = output[s] = {a:source[a] for a in ('Dense','Wide4','MeanMass')}
        methods = search['seeds'][s]['arms']
        for name in ('Key','Full'):
            assert methods[name]['sha']==digest(transfer/f'{s}-{name}.npy')
        prior = np.asarray(methods['Full']['rows'])[:,0]
        gap = max(gap,float(abs(prior-source['Dense']['text']['windows']).max()))
        earlier = paired['results'][s]
        np.testing.assert_array_equal(earlier['Dense']['scores'],source['Dense']['scores'])
        key = methods['Key']
        windows = [v[0] for v in key['rows']]
        result['Search'] = {k:earlier['SearchBase'][k] for k in ('medium','far','scores')}
        result['Search']['text'] = dict(windows=windows,bpb=key['bpb'])
    assert gap<=1e-6
    return weights,output,gap


def bind(cache,archive,prior,recall,probe,votes,transfer,retry):
    assert frozen.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    meta,_,cases,pilot,report = previous.bind(cache,archive,prior,recall,probe)
    setup,base,gap = references(votes,transfer,retry)
    assert all(setup[k]==v for k,v in meta.items())
    meta.update(spec_sha256=digest(SPEC),votes=F215,transfer=F189,retry=F212)
    meta['code'].update(frozen.sources('fold_votes','audit220'))
    return meta,base,gap,cases,pilot,report


def late_checks(m,arm,report,i=8003):
    """Check the normalized inputs and actual contexts of both exact window sizes."""
    packed,actual,hooks = {},{},[]
    def save_qkv(w):
        def hook(mod,inputs,z):
            packed[w] = z[0].unflatten(-1,(-1,3,D))
        return hook
    def save_output(w):
        def hook(mod,inputs):
            actual[w] = inputs[0][0,i]
        return hook
    try:
        for j,w in ((0,1),(3,4)):
            hooks.append(m.layers[j].qkv.register_forward_hook(save_qkv(w)))
            hooks.append(m.layers[j].out.register_forward_pre_hook(save_output(w)))
        m(report[:8192].view(1,-1))
    finally:
        for handle in hooks:
            handle.remove()
    return [float(abs(direct_row(packed[w].cpu().numpy(),w,arm,i)-actual[w].cpu().numpy()).max())
            for w in (1,4)]


def admission(archive,base,gap,cases,pilot,report):
    checked = 0
    for t in (2048,8192):
        for w in (1,4):
            for arm in ARMS:
                check_layout(t,w,arm)
                checked += 1
            for k in WIDTHS:
                assert cost(t,w,'Fold'+str(k))==cost(t,w,'Uniform'+str(k))
    geometry.cache_clear()
    observed = []
    pilots = []
    attention = []
    tokens = pilot[1].flatten(0,2).long().cuda()
    altered = tokens.clone()
    altered[:,1041:] = (tokens[:,1041:]+167)%256
    for seed in names.SEEDS:
        m = frozen.frozen(archive,seed)
        initial = m(tokens)[:,:256].clone()
        for arm in ('Dense','MeanMass'):
            install(m,arm)
            ref = base[str(seed)][arm]
            raw = names.probe.score(m,*cases)
            text = src.text_score(m,report,False)
            old_scores = np.asarray(ref['scores'])
            observed.append((np.count_nonzero(src.pairs(raw)!=src.pairs(old_scores)),
                 abs(raw-old_scores).max(),abs(np.asarray(text['windows'])-ref['text']['windows']).max()))
        for arm in ARMS:
            install(m,arm)
            normal = m(tokens)
            diff = abs(normal-m(altered))
            first = float(abs(normal[:,:256]-initial).max())
            future = float(diff[:,:1041].max())
            visible = float(diff[:,1041:].max())
            scores = names.probe.score(m,*pilot)
            independent = names.audit.log_scores(m,pilot[0],pilot[1].numpy(),False,'cuda')
            pilots.append((first,future,visible,abs(scores-independent).max()))
            attention.extend(late_checks(m,arm,report))
    wrong,score,text = np.asarray(observed).T
    initial,future,visible,pilot_gap = np.asarray(pilots).T
    values = [(wrong.sum(),1024),(score.max(),4096),(text.max(),128),(gap,64),
              (0,checked),(initial.max(),len(pilots)),(future.max(),len(pilots)),
              (visible.min(),len(pilots)),(np.max(attention),len(attention)),(pilot_gap.max(),len(pilots))]
    return [dict(metric=g['metric'],group=g['group'],value=float(value),count=count)
            for g,(value,count) in zip(gates(),values,strict=True)]


def gates():
    spec = frozen.load(SPEC)
    return spec['input']+spec['control']+spec['measurement']


def require(observations):
    for g,item in zip(gates(),observations,strict=True):
        assert (item['metric'],item['group'])==(g['metric'],g['group'])
        v,limit = item['value'],g['limit']
        assert np.isfinite(v) and item['count']>=g['min_count']
        assert {'==':v==limit,'<=':v<=limit,'>=':v>=limit}[g['op']],(g,item)


def speed(trials):
    """Paired ratios, preserving the within-order Dense denominator."""
    seconds,peaks = {},{}
    for order,trial in zip(ORDERS,trials,strict=True):
        assert tuple(v['arm'] for v in trial)==order
        for v in trial:
            t,peak = v['seconds'],v['peak']
            assert np.isfinite(t) and t>0 and peak>=v['resident']>=0
            seconds.setdefault(v['arm'],[]).append(t)
            peaks.setdefault(v['arm'],[]).append(peak)
    result = {}
    for key,values in seconds.items():
        ratios = np.asarray(seconds['Dense'])/values
        result[key] = dict(seconds=float(np.median(values)),speedup=float(np.median(ratios)),
                           low=float(ratios.min()),high=float(ratios.max()),peak=max(peaks[key]))
    return result


def benchmark(m,report):
    """Wall time includes the full model and every data-dependent preparation."""
    batches = report[:-1].view(32,8192).split(2)
    traces = []
    for order in ORDERS:
        round_data = []
        for arm in order:
            install(m,arm)
            geometry.cache_clear()
            warm = m(batches[0])
            assert warm.isfinite().all()
            del warm
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            resident = torch.cuda.memory_allocated()
            start = time.perf_counter()
            for x in batches:
                m(x)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            round_data.append(dict(arm=arm,seconds=elapsed,peak=torch.cuda.max_memory_allocated(),
                                   resident=resident))
        traces.append(round_data)
    geometry.cache_clear()
    return dict(trials=traces,summary=speed(traces))


def paired(data,other,arm,draws):
    delta = np.asarray(data[other]['text']['windows'])-data[arm]['text']['windows']
    interval = np.percentile(delta[draws].mean(1),[2.5,97.5])
    return dict(gain=float(delta.mean()),ci=interval.tolist(),
                passed=bool(delta.mean()>=.005 and interval[0]>0))


def summary(records):
    rng = np.random.default_rng(220)
    draws = rng.integers(0,32,(5000,32))
    by_start = {}
    for s,data in records.items():
        def loss(k):
            return data[k]['text']['bpb']
        def wins(k):
            return data[k]['medium']['both']
        ordinary = {k:loss(k)<=loss('Dense')+.05 for k in data}
        medium = {k:5*wins(k)>=4*wins('Dense') for k in data}
        contrasts = {f'Fold{k}-Uniform{k}':paired(data,f'Uniform{k}',f'Fold{k}',draws) for k in WIDTHS}
        for control in ('Unit32','MeanMass','Search','Dense'):
            contrasts['Fold32-'+control] = paired(data,control,'Fold32',draws)
        by_start[s] = dict(contrasts=contrasts,ordinary=ordinary,medium=medium,
                           over_dense={k:loss(k)-loss('Dense') for k in data})
    focus = [s['contrasts']['Fold32-Uniform32'] for s in by_start.values()]
    passed = all(v['passed'] for v in focus)
    threshold = all(v['gain']>=.005 for v in focus)
    joint = {k:all(v['ordinary'][k] and v['medium'][k] for v in by_start.values())
             for k in records['1461']}
    return dict(starts=by_start,joint=joint,
                decision='success' if passed else ('inconclusive' if threshold else 'negative'))


def evaluate(m,arm,report,cases,saved):
    rows,ids = cases
    install(m,arm)
    text = src.text_score(m,report,saved is not None)
    if saved is None:
        raw = names.probe.score(m,rows,ids)
    else:
        raw = np.asarray(saved['scores'])
        check = names.audit.log_scores(m,rows,ids.numpy(),False,'cuda')
        np.testing.assert_allclose(raw,check,atol=1e-6,rtol=0)
        for k in text:
            np.testing.assert_allclose(text[k],saved['text'][k],atol=1e-7,rtol=0)
        text = saved['text']
    assert raw.shape==(256,2,2) and np.isfinite(raw).all()
    return dict(scores=raw.tolist(),text=text,medium=names.measure(raw[:128],rows[:128]),
                far=names.measure(raw[128:],rows[128:]),slots=work(8192,arm)['total']['slots'])


@torch.inference_mode()
def main(mode,out,cache,archive,prior,recall,probe,votes,transfer,retry):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    meta,records,gap,cases,pilot,report = bind(cache,archive,prior,recall,probe,votes,transfer,retry)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    if mode=='preflight':
        observations = admission(archive,records,gap,cases,pilot,report)
        print(observations,flush=True)
        require(observations)
        write(path,dict(**meta,observations=observations))
        return
    assert mode in ('run','verify')
    setup = frozen.load(path)
    assert all(setup[k]==v for k,v in meta.items())
    require(setup['observations'])
    replay = mode=='verify'
    saved = frozen.load(out/'scores.json') if replay else None
    timings = {}
    for seed in names.SEEDS:
        s = str(seed)
        m = frozen.frozen(archive,seed)
        data = records[s]
        for arm in ARMS:
            prior_score = saved['records'][s][arm] if replay else None
            data[arm] = v = evaluate(m,arm,report,cases,prior_score)
            print(s,arm,round(v['text']['bpb'],6),v['medium']['both'],v['far']['both'],flush=True)
        if replay:
            result = saved['timings'][s]
            assert speed(result['trials'])==result['summary']
        else:
            result = benchmark(m,report)
        timings[s] = result
        print(s,'Fold32 timing',result['summary']['Fold32'],flush=True)
        del m
    costs = {str(t):{a:work(t,a) for a in ARMS} for t in (2048,8192)}
    result = dict(setup=digest(path),records=records,costs=costs,timings=timings,summary=summary(records))
    if replay:
        assert saved==result
    write(out/('verified.json' if replay else 'scores.json'),result)
    print(mode,result['summary']['decision'],result['summary']['joint'],flush=True)


if __name__=='__main__':
    with names.normalized(capacity=2048):
        main(sys.argv[1],*map(Path,sys.argv[2:]))
