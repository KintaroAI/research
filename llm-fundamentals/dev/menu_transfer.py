"""F211. F208 temporal allocations in the actual tiled F157 language reader."""
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

import attention_menu as menu
from crossed_graph import digest, write
import search_reader as reader
import search_routes as audit
import search_transfer as old
import search_tree as tree

SPEC = audit.HERE.parent/'tasks/00199-menu-transfer.json'
F189 = '70a7062065066c8265d8b915353923160c4c72019e5ad810409ee3e7542221ab'
F208 = 'ac49f0d5b7facb262bfb8c34a90c76a6f47638a7d3058830b2c568f3dca52cf6'
TESTS = ('Early','All','Static','Tuned')
ARMS = ('Full','Time8','Uniform',*TESTS,*('Random'+arm for arm in TESTS))
T,N = old.T,old.N


def geometry(t):
    """Tile counts depend on prefix length alone. No token values or attention matrix."""
    if t<256 or t&(t-1):
        raise ValueError('power-of-two length >=256 required')
    anchor = np.arange(0,t,32)
    cut = np.maximum(0,anchor//128-1)*128
    kept = np.zeros_like(cut)
    cap = 0
    valid,depths = [],[]
    probes = np.zeros_like(cut)
    pads = []
    for depth in reversed(range(t.bit_length()-5)):
        w = 32<<depth
        available = 2*kept+(cut//w)%2
        probes += available
        slots = 2*cap+1
        pads.append(slots)
        if slots>4:
            valid.append(np.arange(slots-4)<(available-4)[:,None])
            depths.extend([depth]*(slots-4))
        cap = min(4,slots)
        kept = np.minimum(4,available)
    mask = np.concatenate(valid,axis=-1)
    depths = np.array(depths,dtype=np.int64)
    assert np.all(mask@(32<<depths)+kept*32==cut)
    return dict(t=t,anchor=anchor,cut=cut,valid=mask,depth=depths,kept=kept,probes=probes,pads=pads)


def profiles(arm,fits):
    name = arm.removeprefix('Random')
    if name=='Uniform':
        return ['Time8']*16
    if name in ('Early','All'):
        n = 8 if name=='Early' else 16
        return ['ShortSharp']*n+['Time8']*(16-n)
    return fits[name]


def compile_level(names,g,device,shuffle):
    """Resolve static counts once, before any prompt. Dynamic heads retain only thresholds."""
    width = 32<<g['depth']
    mask = g['valid']
    c = mask.sum(1)
    shape = (4,*mask.shape)
    coeff = np.full((4,1,1),-1)
    base = np.full(shape,8)
    high = np.full_like(coeff,8)
    low = np.full_like(coeff,8)
    more,less = [np.zeros((4,len(c),1),np.int64) for _ in range(2)]
    perm = np.broadcast_to(np.arange(len(width)),shape).copy() if shuffle else None
    for h,name in enumerate(names):
        ix = menu.PROFILES.index(name)-1
        if ix>=8:
            coeff[h] = (0,1,3)[ix//4-2]
            hi,lo,div,ratio = ((16,4,8,2),(16,4,4,2),(32,4,7,6),(32,2,5,4))[ix%4]
            high[h],low[h] = hi,lo
            more[h,:,0] = np.where(c>=16,c//div,0)
            less[h] = ratio*more[h]
        for tile,valid in enumerate(mask):
            if coeff[h,0,0]<0 and name!='Time8':
                base[h,tile,valid] = menu.profile(name,width[valid],np.zeros(c[tile]))
            if perm is not None:
                seed,layer = shuffle
                rng = np.random.default_rng([211,seed,layer,h,tile])
                perm[h,tile,valid] = rng.permutation(np.flatnonzero(valid))
    def to(v):
        return torch.as_tensor(v,dtype=torch.long,device=device)
    dynamic = bool((coeff>=0).any())
    offset = np.cumsum([0]+[g['t']//(2**i) for i in range(g['t'].bit_length()-1)])
    return dict(names=names,dynamic=dynamic,bins=int(65+3*g['depth'].max()),base=to(base),
                more=to(more),less=to(less),high=to(high),low=to(low),coeff=to(coeff),
                valid=torch.as_tensor(mask,device=device),depth=to(g['depth']),
                perm=to(perm) if perm is not None else None,
                offset=to(offset),sizes=to(1<<np.arange(len(offset))),
                logp=to([max(0,p.bit_length()-1) for p in range(33)]),
                logs=torch.tensor([math.log(2**i) for i in range(len(offset))],
                                  dtype=torch.float32,device=device))


def compile_plan(t,arm,fits,seed,device):
    if arm in ('Full','Time8'):
        return None
    g = geometry(t)
    labels = profiles(arm,fits)
    return [compile_level(labels[4*i:4*i+4],g,device,(seed,i) if arm.startswith('Random') else None)
            for i in range(4)]


def allocate(meta,scores):
    """Scores are in chronological order inside each scale. Stable linear bucket ranks."""
    parts = meta['base']
    if meta['dynamic']:
        valid = meta['valid'][None].expand_as(parts)
        bins = meta['bins']
        key = (4*scores).floor().long().clamp(-32,32)+32
        digits = key+meta['depth']*meta['coeff'].clamp_min(0)
        freq = torch.zeros((*digits.shape[:-1],bins),device=digits.device,dtype=torch.long)
        freq.scatter_add_(-1,digits,valid.long())
        cumulative = freq.cumsum(-1)
        count = freq.gather(-1,digits)
        through = cumulative.gather(-1,digits)
        lower,higher = through-count,cumulative[...,-1:]-through
        # Only the single bucket crossing each boundary requires a stable tie break.
        def boundary(before,k,reverse):
            eligible = (before<k)&valid
            tied = eligible & (before+count>k)
            rank = (tied.flip(-1).cumsum(-1).flip(-1) if reverse else tied.cumsum(-1))
            return eligible & (~tied | (rank<=k-before))
        up = boundary(higher,meta['more'],False)
        down = boundary(lower,meta['less'],True)
        parts = torch.where(up,meta['high'],torch.where(down,meta['low'],parts))
    if meta['perm'] is not None:
        parts = parts.gather(-1,meta['perm'])
    return parts


def route(q,levels,cut):
    """Reproduce F189's beam and keep the scored rejected parents without rescanning."""
    kept = torch.empty((*q.shape[:2],0),dtype=torch.long,device=q.device)
    starts,weights,order = [],[],[]
    offset = 0
    for level in reversed(levels):
        n = cut//level.size
        boundary = torch.where(n%2==1,n-1,-1)
        kids = torch.stack((2*kept,2*kept+1),dim=-1).flatten(-2).clamp_min(-1)
        ids = torch.cat([kids,boundary[None,:,None].expand(q.size(0),-1,1)],-1)
        ids = ids.sort(dim=-1).values
        score = tree.rank(q,level,ids,'Mean')
        rank = score.masked_fill(ids<0,-torch.inf).argsort(dim=-1,descending=True,stable=True)
        chosen = ids.gather(-1,rank)
        kept = chosen[...,:4]
        if ids.size(-1)>4:
            rest = chosen[...,4:]
            # At most five rejected slots at a depth. Preserve the original beam
            # order for the final attention while assigning stable chronological ties.
            chrono = rest.masked_fill(rest<0,level.k.shape[1]).argsort(dim=-1,stable=True)
            order.append(chrono+offset)
            starts.append(rest*level.size)
            weights.append(score.gather(-1,rank[...,4:])/8)
            offset += rest.size(-1)
    return kept,torch.cat(starts,-1),torch.cat(weights,-1),torch.cat(order,-1)


def owner_index(parts):
    """Linear packing without a search over the parent list for each slot."""
    starts = parts.cumsum(-1)-parts
    width = 8*parts.size(-1)
    flag = parts.new_zeros((*parts.shape[:-1],width))
    flag.scatter_(-1,starts,1)
    owner = flag.cumsum(-1)-1
    offset = torch.arange(width,device=parts.device)-starts.gather(-1,owner)
    return owner,offset


def tiled(z,meta,inspect=False):
    t,h,_,d = z.shape
    assert (h,d)==(4,64) and t==32*meta['base'].shape[1]
    q,k,v = z.transpose(0,1).unbind(2)
    device = z.device
    pos = torch.arange(t,device=device).reshape(-1,32)
    anchor = pos[:,0]
    # Use F189's exact reduction order on 4-byte and coarser groups.
    means = tree.build(k,v,leaf=4)
    winners,x,s,chron = route(q[:,::32],means[3:],tree.local_start(anchor))
    ordered = allocate(meta,s.gather(-1,chron))
    parts = torch.empty_like(ordered).scatter_(-1,chron,ordered)
    if meta.get("record",False):
        meta['allocation'] = ordered
        meta['trace'] = dict(parts=ordered,starts=x.gather(-1,chron),scores=s.gather(-1,chron),winners=winners)
    owner,offset = owner_index(parts)
    parent = x.gather(-1,owner)
    powers = 5+meta['depth']-meta['logp'][parts]
    scale = powers.gather(-1,owner)
    divisor = meta['sizes'][scale]
    row = meta['offset'][scale]+parent//divisor+offset
    row = row.masked_fill(parent<0,-1)
    local = (anchor//128*128)[:,None]+torch.arange(-128,128,device=device)
    old_pos = (winners.unsqueeze(-1)*32+torch.arange(32,device=device)).flatten(-2)
    ids = torch.cat([local.expand(h,-1,-1),old_pos,row],-1)
    # A packed tensor of O(log t) slots per tile. No query-by-prompt rectangle.
    table = [torch.stack((k,v),dim=2),
             torch.stack((k.unflatten(1,(-1,2)).mean(2),v.unflatten(1,(-1,2)).mean(2)),dim=2)]
    table += [torch.stack((a.k,a.v),dim=2) for a in means]
    keys,values = tree.take(torch.cat(table,1),ids).unbind(-2)
    invalid = (ids[...,None,:]<0)|((ids[...,None,:]<t)&(ids[...,None,:]>pos[...,None]))
    logs = torch.cat([q.new_zeros((*row.shape[:-1],384)),meta['logs'][scale]],-1)
    bias = logs.unsqueeze(-2).expand(h,t//32,32,-1).masked_fill(invalid,-torch.inf)
    y = F.scaled_dot_product_attention(q.unflatten(1,(-1,32)),keys,values,attn_mask=bias)
    output = y.flatten(1,2).transpose(0,1).flatten(1)
    if not inspect:
        return output
    return output,dict(winners=winners,start=x,score=s,chron=chron,parts=parts,
                       ids=ids,substart=parent+divisor*offset,size=divisor,valid=parent>=0)


def forward(model,x,arm,plans):
    if plans is None:
        assert arm in ('Full','Time8')
        return old.forward(model,x,arm)
    iterator = iter(plans)
    return reader.forward(model,x,arm,attend=lambda z,_:tiled(z,next(iterator)))


def bind(cache,archive,prior,source):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    assert digest(SPEC.with_suffix('.md'))==audit.load(SPEC)['plan_sha256']
    for directory,expected,spec in ((prior,F189,old.SPEC),(source,F208,menu.SPEC)):
        assert digest(directory/'verified.json')==expected
        record = audit.load(directory/'verified.json')
        assert record['setup']==digest(directory/'setup.json') and record['decision']=='success'
        setup = audit.load(directory/'setup.json')
        assert digest(spec)==setup['spec_sha256']
        assert digest(spec.with_suffix('.md'))==audit.load(spec)['plan_sha256']
        assert setup['code']==audit.sources(*setup['code'])
    assert setup['driver']==digest(Path(menu.__file__))
    earlier = audit.load(prior/'setup.json')
    transfer = audit.load(prior/'verified.json')['seeds']
    weights = {str(k):v for k,v in audit.WEIGHTS.items()}
    assert earlier['weights']==weights and earlier['inputs']==audit.STREAM
    fitted = {}
    for seed in audit.WEIGHTS:
        key = str(seed)
        for arm,r in transfer[key]['arms'].items():
            assert r['sha']==digest(prior/f'{seed}-{arm}.npy')
        src = record['records'][key]
        path = source/f'{seed}.npz'
        assert src['sha']==digest(path)
        with np.load(path) as saved:
            chosen = [menu.pick(v) for v in saved['validation']]
        fitted[key] = {k:[menu.PROFILES[v[k]] for v in chosen] for k in ('Static','Tuned')}
        assert len(chosen)==16 and all(fitted[key][k]==src['fitted'][k] for k in fitted[key])
    assert torch.cuda.device_count()==1 and torch.get_float32_matmul_precision()=='highest'
    data = audit.inputs(cache,archive,'report')
    inputs = data[256*T:288*T+1]
    assert np.array_equal(inputs[1:].reshape(N,T),np.stack([data[i*T+1:(i+1)*T+1] for i in range(256,288)]))
    val = audit.inputs(cache,archive)
    info = dict(spec_sha256=digest(SPEC),driver=digest(Path(__file__)),weights=weights,inputs=audit.STREAM,
                prior=F189,replay=F208,profiles=fitted,torch=str(torch.__version__),numpy=np.__version__,
                device=torch.cuda.get_device_name(),code=audit.sources(*earlier['code'],'attention_menu'))
    return info,torch.as_tensor(val[:T+1],device='cuda'),torch.as_tensor(inputs,device='cuda'),transfer


def raw_read(z,start,positions,starts,widths,counts,winners):
    """Independent reference. Take all aligned means directly on uncompressed input."""
    x = z.astype(float)
    cut = max(0,start//128-1)*128
    keys = (winners[winners>=0,None]*32+np.arange(32)).ravel()
    means = [x[keys,1:]]
    sizes = [np.ones(len(keys))]
    for i,w,p in zip(starts,widths,counts,strict=True):
        means.append(x[i:i+w,1:].reshape(p,w//p,2,64).mean(1))
        sizes.append(np.full(p,w//p))
    total = np.concatenate(sizes)
    assert total.sum()==cut
    memory = np.concatenate(means)
    result = []
    for t in positions:
        kv = np.concatenate([memory,x[cut:t+1,1:]])
        masses = np.r_[total,np.ones(t+1-cut)]*np.exp(kv[:,0]@x[t,0]/8)
        result.append((masses/masses.sum())@kv[:,1])
    return np.stack(result)


def check_layer(z,meta):
    """Offline checks on real validation states. No reference work inside deployed inference."""
    t = len(z)
    result,observed = tiled(z,meta,inspect=True)
    q,k,v = z.transpose(0,1).unbind(2)
    cut = tree.local_start(torch.arange(0,t,32,device=z.device))
    official = tree.descend(q[:,::32],tree.build(k,v,leaf=4)[3:],cut)
    starts = torch.cat([i*node.size for node,i in official.rejected],-1)
    assert torch.equal(observed['winners'],official.winners)
    assert torch.equal(observed['start'],starts)
    keep = meta['valid'].cpu().numpy()
    width = (32<<meta['depth']).cpu().numpy()
    counts = observed['parts'].gather(-1,observed['chron']).cpu().numpy()
    addr = observed['start'].gather(-1,observed['chron']).cpu().numpy()
    scores = observed['score'].gather(-1,observed['chron']).cpu().numpy()
    perm = meta['perm'].cpu().numpy() if meta['perm'] is not None else None
    assert np.array_equal(addr>=0,np.broadcast_to(keep,addr.shape))
    assert np.all(counts.sum(-1)==8*len(width))
    assert np.all(counts<=width) and np.all(counts[:,~keep]==8)
    valid = observed['valid'].cpu().numpy()
    np.testing.assert_array_equal(valid.sum(-1),np.broadcast_to(8*keep.sum(-1),valid.shape[:2]))
    # Audit coverage on every tile, independent of the beam identity check.
    winner = observed['winners'].cpu().numpy()
    left = np.concatenate([winner*32,observed['substart'].cpu().numpy()],-1)
    span = np.concatenate([np.full_like(winner,32),observed['size'].cpu().numpy()],-1)
    active = np.concatenate([winner>=0,valid],-1)
    assert np.all((left[active]%span[active])==0)
    order = np.argsort(np.where(active,left,t),axis=-1)
    lengths = np.take_along_axis(np.where(active,span,0),order,axis=-1)
    sorted_x = np.take_along_axis(left,order,axis=-1)
    assert np.all((lengths==0)|(sorted_x==lengths.cumsum(-1)-lengths))
    assert np.all(lengths.sum(-1)==cut.cpu().numpy())
    gap = []
    for h,name in enumerate(meta['names']):
        for tile,mask in enumerate(keep):
            idx = np.flatnonzero(mask)
            expected = menu.profile(name,width[mask],scores[h,tile,mask].astype(float))
            if perm is not None:
                expected = expected[np.searchsorted(idx,perm[h,tile,mask])]
            assert np.array_equal(counts[h,tile,mask],expected)
        tile = t//32-1
        mask = keep[tile]
        start = 32*tile
        positions = [start,start+15,start+31]
        expected = raw_read(z[:,h].cpu().numpy(),start,positions,addr[h,tile,mask],width[mask],
                            counts[h,tile,mask],winner[h,tile])
        current = result.view(t,4,64)[positions,h].cpu().numpy()
        gap.extend(abs(current-expected).max(1).tolist())
    return gap


def known(device,fits):
    gen = torch.Generator(device=device).manual_seed(211)
    z = torch.randn((4096,4,3,64),device=device,generator=gen)
    z[:,:,1] = 0
    direct = (z[:,:,2].double().cumsum(0)/torch.arange(1,4097,device=device)[:,None,None]).flatten(1)
    return max(float(abs(tiled(z,compile_plan(4096,arm,fits,1461,device)[0])-direct).max())
               for arm in ARMS[2:])


def preflight(archive,val,profiles_by_seed):
    x = val[:-1]
    split = T//2+13
    changed = x.clone()
    changed[split:] = 255-x[split:]
    uniform = known(x.device,profiles_by_seed['1461'])
    native,edit,future,errs,same,direct = [],[],[],[],[],[]
    for seed in audit.WEIGHTS:
        m = audit.frozen(archive,seed)
        assert not m.embed._forward_hooks
        fits = profiles_by_seed[str(seed)]
        layers = [torch.stack((q,k,v),dim=2).transpose(0,1) for q,k,v,_ in audit.dense_heads(m,x)]
        for arm in ARMS:
            plans = compile_plan(T,arm,fits,seed,x.device)
            z = forward(m,x,arm,plans)
            assert z.isfinite().all()
            if arm=='Full':
                native.append(float(reader.score(z,val[1:])[:,0].mean()))
            if arm=='Time8':
                baseline = z
            if arm=='Uniform':
                same.append(float(abs(baseline-z).max()))
            if plans is not None:
                for a,level in zip(layers,plans,strict=True):
                    direct.extend(check_layer(a,level))
            delta = abs(z-forward(m,changed,arm,plans))
            edit.append(float(delta[split:].max()))
            future.append(float(delta[:split].max()))
            errs.append(reader.check_score(z,val[1:]))
            print(seed,arm,'edit, suffix leak, score, raw',edit[-1],future[-1],errs[-1],
                  max(direct,default=0),flush=True)
    assert max(native)<1 and min(edit)>.0001
    assert max([uniform]+future+errs+same+direct)<=1e-4
    checks = {('errors','identity'):(0,2),('errors','profiles'):(0,64),
              ('errors','targets'):(0,N*T),('max','native'):(max(native),2*T),
              ('max','uniform'):(uniform,len(ARMS)-2),('min','edit'):(min(edit),len(edit)),
              ('max','time8'):(max(same),len(same)),('max','future'):(max(future),len(future)),
              ('max','score'):(max(errs),len(errs)),('max','direct'):(max(direct),len(direct)),
              ('errors','layout'):(0,len(direct)//3)}
    spec = audit.load(SPEC)
    print('admission',checks,flush=True)
    return [dict(metric=r['metric'],group=r['group'],value=float(v),count=n)
            for r in spec['input']+spec['control']+spec['measurement']
            for v,n in [checks[r['metric'],r['group']]]]


def accounting(t,arm,plans):
    """Per prompt across four layers and four heads. Keep different units separate."""
    if arm=='Full':
        return dict(causal_pairs=16*t*(t+1)//2,rectangle_pairs=16*t*t,
                    note='Native causal SDPA can skip masked work.')
    g = geometry(t)
    width = len(g['depth'])
    counts = g['valid'].sum(1)
    exact = np.arange(1,t+1)-g['cut'].repeat(32)+g['kept'].repeat(32)*32
    cells = 8*counts.repeat(32)
    n = t//32
    common = 16*n
    active = 0
    singletons = 0
    plan_bytes = 0
    histogram = 0
    for meta in plans or ():
        table = meta.pop('allocation').cpu().numpy()
        valid = g['valid'][None]
        assert np.all(table.sum(-1)==8*width)
        assert np.all(np.where(valid,0,table)==np.where(valid,0,8))
        assert np.all((table*valid).sum(-1)==8*counts)
        active += int((table!=8).any(-1).sum())
        singletons += int(((table==(32<<g['depth']))&valid).sum())
        plan_bytes += sum(v.numel()*v.element_size() for v in meta.values() if torch.is_tensor(v))
        if meta['dynamic']:
            histogram += 4*n*meta['bins']
    packed = 16*t*(384+8*width)
    padded = width*common
    shuffled = padded if arm.startswith('Random') else 0
    # One four-byte reduction, then pairwise averages, for K and V.
    mean_ops = 2*16*(t+2*(t//4-1))
    if plans is not None:
        mean_ops += 2*16*t
    # Original layout only gathered scales that can have rejected nodes.
    summary_rows = (t-1 if plans is not None else
                    sum(t//(4<<int(d)) for d in np.unique(g['depth'])))
    charges = dict(beam=common*2*sum(w*w for w in g['pads']),
                   packing=padded*8*(12 if plans is not None else 3),
                   allocation=padded*64 if plans is not None else 0,
                   buckets=8*histogram,permutation=shuffled)
    return dict(causal_pairs=int(16*(cells+exact).sum()),rectangle_pairs=packed,
                eligible_bytes=int(32*(counts>=16).sum()),tiles=common,slots=384+8*width,
                summaries=int(16*cells.sum()),parents=int(16*counts.sum()),padded_parents=padded,
                first_nonuniform_tiles=active,first_singleton_groups=singletons,
                probe_dots=int(16*g['probes'].sum()),padded_probe_dots=common*sum(g['pads']),
                padded_vector_ops=2*packed+common*sum(g['pads']),mean_vector_ops=mean_ops,
                compiled_bytes=plan_bytes,gather_table_bytes_per_layer=(t+summary_rows)*2*4*64*4,
                scalar_allowance=charges)



def save_trace(out,seed,arm,plans,verify):
    if plans is None:
        return None
    blocks = [meta.pop('trace') for meta in plans]
    data = {k:torch.stack([block[k] for block in blocks]).cpu().numpy().astype(dtype)
            for k,dtype in [('parts',np.uint8),('starts',np.int32),('scores',np.float32),('winners',np.int16)]}
    path = out/f'{seed}-{arm}-first.npz'
    if not verify:
        np.savez(path,**data)
    with np.load(path,allow_pickle=False) as saved:
        assert set(data)==set(saved.files)
        for k,v in data.items():
            np.testing.assert_array_equal(saved[k],v)
    return digest(path)


def describe(data):
    x = data.astype(float)
    assert x.shape==(N,T,2) and np.isfinite(x).all()
    assert (x[:,:,0]>=0).all() and np.isin(x[:,:,1],[0,1]).all()
    loss,error = x.mean((0,1))
    return dict(bpb=float(loss),error=float(error),quarters=x.reshape(N,4,-1,2).mean((0,2)).tolist(),
                rows=x.mean(1).tolist())


def trial(model,raw,out,seed,arm,fits,verify):
    path = out/f'{seed}-{arm}.npy'
    torch.cuda.synchronize()
    begin = time.monotonic()
    plans = compile_plan(T,arm,fits,seed,raw.device)
    torch.cuda.synchronize()
    prepared = time.monotonic()-begin
    for level in plans or ():
        level['record'] = True
    forward(model,raw[:T],arm,plans)
    for level in plans or ():
        level['record'] = False
    trace = save_trace(out,seed,arm,plans,verify)
    cost = accounting(T,arm,plans)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = time.monotonic()
    buf = []
    for x in raw.unfold(0,T+1,T):
        z = forward(model,x[:-1],arm,plans)
        buf.append(reader.score(z,x[1:]))
    torch.cuda.synchronize()
    elapsed = time.monotonic()-begin
    peak = torch.cuda.max_memory_allocated()/2**20
    data = torch.stack(buf).cpu().numpy()
    if verify:
        np.testing.assert_array_equal(data,np.load(path,allow_pickle=False))
        record = audit.load(out/'scores.json')['seeds'][str(seed)]['arms'][arm]
        elapsed,prepared,peak = (record[k] for k in ('seconds','prepare_seconds','peak_MiB'))
    else:
        np.save(path,data)
    row = dict(describe(data),sha=digest(path),trace=trace,work=cost,
               seconds=elapsed,prepare_seconds=prepared,peak_MiB=peak)
    print(seed,arm,'bits, error, s, setup s, MiB',
          *(round(row[k],6) for k in ('bpb','error','seconds','prepare_seconds','peak_MiB')),flush=True)
    return row


def decision(arms,prior):
    scores = {name:np.asarray(v['rows'])[:,0] for name,v in arms.items()}
    trusted = prior['arms']
    comparisons = {}
    for candidate in TESTS:
        comparisons[candidate] = {}
        for key in ('Full','Time8','Random'+candidate,'Static','Early'):
            if key!=candidate:
                comparisons[candidate][key] = reader.paired(scores[key]-scores[candidate],211)
        for key in ('Key','Time16'):
            ref = np.asarray(trusted[key]['rows'])[:,0]
            comparisons[candidate]['F189-'+key] = reader.paired(ref-scores[candidate],211)
    def gain(test):
        return test['gain']>=.005 and test['ci'][0]>0
    passes = {name:table['Full']['gain']>=-.05 and gain(table['Time8']) and gain(table['Random'+name])
              for name,table in comparisons.items()}
    return dict(arms=arms,comparisons=comparisons,passed=passes['Early'],tests=passes,
                extra=gain(comparisons['Tuned']['Static']))


@torch.inference_mode()
def main(mode,out,cache,archive,prior,source):
    info,val,raw,ref = bind(cache,archive,prior,source)
    out.mkdir(exist_ok=True,parents=True)
    gate = out/'setup.json'
    if mode=='preflight':
        write(gate,dict(info,observations=preflight(archive,val,info['profiles'])))
        return
    verify = mode=='verify'
    assert mode in ('run','verify') and all(audit.load(gate)[k]==v for k,v in info.items())
    seeds = {}
    for seed in audit.WEIGHTS:
        model = audit.frozen(archive,seed)
        assert not model.embed._forward_hooks
        fits = info['profiles'][str(seed)]
        arms = {}
        for name in ARMS:
            arms[name] = trial(model,raw,out,seed,name,fits,verify)
            if name in ('Time8','Full'):
                assert abs(arms[name]['bpb']-ref[str(seed)]['arms'][name]['bpb'])<=1e-4
            else:
                # The entire first quarter is below the F208 eligibility threshold.
                end = T if name=='Uniform' else T//4
                np.testing.assert_allclose(np.load(out/f'{seed}-Time8.npy')[:,:end],
                                           np.load(out/f'{seed}-{name}.npy')[:,:end],atol=1e-4,rtol=0)
            if name!='Full':
                for key in ('causal_pairs','rectangle_pairs','probe_dots','padded_probe_dots'):
                    assert arms[name]['work'][key]==arms['Time8']['work'][key]
        result = decision(arms,ref[str(seed)])
        seeds[str(seed)] = result
        print(seed,result['tests'],'extra',result['extra'],flush=True)
    passes = sum(r['passed'] for r in seeds.values())
    obj = dict(setup=digest(gate),seeds=seeds,decision=('negative','inconclusive','success')[passes],
               extra=all(r['extra'] for r in seeds.values()))
    if verify:
        assert obj==audit.load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),obj)
    print(mode,obj['decision'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
