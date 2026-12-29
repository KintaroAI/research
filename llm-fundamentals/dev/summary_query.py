"""F204. Select one exact old span using only decoded estimates and the recent prompt."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import crossed
from crossed_graph import digest, write
import latent_codec as codec
import search_routes as audit
import summary_history as old
import summary_recursive as root
import summary_source as common

SPEC = common.SPECS/'00192-summary-query.json'
F200 = 'a50fabdd79e1197fd43379f41030a54031bb180a960d7636c99d58ff3c92d9bf'
STEPS = 17
BUDGETS = (4,64)
QUERY = ('Rise','Mass','Third','Past')
FIXED = ('Early','Last','Random')
CONTROLS = dict(Raw='Raw',Ordered='Ordered',Oracle4='Oracle')
ARMS = ('Raw','Ordered')+tuple(a+str(b) for b in BUDGETS for a in (*QUERY,*FIXED,'Oracle'))


def bind(history,*paths):
    assert digest(SPEC.with_suffix('.md'))==audit.load(SPEC)['plan_sha256']
    info,models,roots,rows,ids,_ = old.bind(*paths)
    assert digest(history/'verified.json')==F200
    results = audit.load(history/'verified.json')
    assert results['setup']==digest(history/'setup.json')
    setup = audit.load(history/'setup.json')
    assert all(setup[k]==v for k,v in info.items())
    assert results['rows']==json.loads(json.dumps(rows))
    reference = {}
    for key,archive in CONTROLS.items():
        path = history/(archive+'.npz')
        assert digest(path)==results['results'][archive]['rows']
        with np.load(path) as data:
            reference[key] = data['scores']
    info.update(history=F200,history_driver=info['driver'],driver=digest(Path(__file__)),
                spec_sha256=digest(SPEC))
    return info,models,roots,rows,ids,reference


def encode(models,roots,raw,cuts):
    _,first,_,mu,scale = models
    m,stats = roots['Ordered']
    assert all(c>=64 and c%64==0 for c in cuts)
    blocks = torch.cat([states[:,:c].reshape(-1,64,256) for states,c in zip(raw,cuts,strict=True)])
    child = first.encode(((blocks-mu)/scale).view(-1,8,256)).view(-1,8,256)
    message = m.encode(root.standardize(child,stats))
    assert message.shape==(2*sum(cuts)//64,256) and message.dtype==torch.float32
    return message


def decode(models,roots,packet,cuts):
    """The entire old-memory input at this point consists of FP32 roots."""
    _,first,_,mu,scale = models
    m,stats = roots['Ordered']
    children = root.expand(m,packet,stats)
    estimate = first.decoder(children.flatten(0,1))*scale+mu
    assert estimate.isfinite().all()
    return [v.reshape(2,c,256) for v,c in
            zip(estimate.flatten(0,1).split([2*c for c in cuts]),cuts,strict=True)]


def prompt(models,roots,x,rows):
    """Process only the prompt. Right padding keeps the F200 shapes unchanged."""
    t = old.positions(rows,'target',x.device)
    past = torch.arange(x.shape[-1],device=x.device)[None,:]<t[:,None]
    erased = x.masked_fill(~past[:,None,None,:],0)
    assert torch.equal(erased[:,:,0],erased[:,:,1])
    h = old.lower(models[0],erased)
    raw = old.earlier(h,rows)
    cuts = [r['cut'] for r in rows]
    packet = encode(models,roots,raw,cuts)
    estimated = decode(models,roots,packet,cuts)
    recent = [z[:,0,r['cut']:r['target']].clone() for z,r in zip(h,rows,strict=True)]
    assert all(128<=p.size(1)<192 for p in recent)
    return estimated,recent,raw


def probabilities(src,estimate,recent,check=False):
    """Cross old estimates with recent prompts. No old exact records or task metadata."""
    assert src.kind=='dense' and src.order is None and len(estimate)==len(recent)==2
    cut = estimate.size(1)
    x = torch.stack([torch.cat((a,b),0) for a in estimate for b in recent])
    n = x.size(1)
    assert recent.size(1)>=STEPS
    pos = torch.arange(n,device=x.device)
    forbid = pos[None,:]>pos[-STEPS:,None]
    result,error = [],0.
    for level in (2,3):
        layer = src.layers[level]
        packed = layer.qkv(layer.norm1(x)).view(4,n,4,3,64)
        q,k,_ = packed.transpose(1,2).unbind(3)
        logits = (q[:,:,-STEPS:] @ k.transpose(-1,-2))/8
        p = logits.masked_fill(forbid,-torch.inf).double().softmax(-1)
        if check:
            # Recompute each row on its own allowed prefix using FP64 dot products.
            for j,i in enumerate(range(n-STEPS,n)):
                query = packed[:,i,:,0].double()
                keys = packed[:,:i+1,:,1].double()
                w = (query[:,None]*keys).sum(-1)/8
                u = (w-w.amax(1,keepdim=True)).exp()
                ref = (u/u.sum(1,keepdim=True)).transpose(1,2)
                error = max(error,float((p[:,:,j,:i+1]-ref).abs().max()))
                assert not p[:,:,j,i+1:].any()
        result.append(torch.stack([p[:,:,:-1,:cut].mean(2),p[:,:,-1,:cut]],1))
        if level==2:
            # Reuse the projected QKV instead of projecting layer three twice.
            y = x+layer.out(crossed.attend(packed,'dense'))
            z = y+layer.down(F.gelu(layer.up(layer.norm2(y)),approximate='tanh'))
            if check:
                torch.testing.assert_close(z,layer(x,'dense'),atol=1e-5,rtol=0)
            x = z
    table = torch.cat(result,2).reshape(2,2,2,8,cut).cpu().numpy()
    assert np.isfinite(table).all()
    return table,error


def budget(name):
    if name in ('Raw','Ordered'):
        return 0
    return 64 if name.endswith('64') else 4


def addresses(table):
    """[old,recent,past-or-last,head,offset] to one address per old/recent pair."""
    early,last = table[:,:,0],table[:,:,1]
    rise = np.maximum(0.,last-early)
    signals = dict(Rise=rise.sum(2),Third=rise[:,:,:4].sum(2),Mass=last.sum(2),Past=early.sum(2))
    output = {}
    for method,signal in signals.items():
        for b in BUDGETS:
            windows = np.lib.stride_tricks.sliding_window_view(signal,b,axis=-1)
            step = b if b==64 else 1
            choice = np.argmax(windows[:,:,::step].sum(-1),-1)*step
            output[method+str(b)] = choice.astype('<u2')
    return output


def fixed(cut,rng):
    out = {}
    for b in BUDGETS:
        random = rng.integers(cut-3) if b==4 else rng.integers(cut//64)*64
        for key,start in zip(FIXED,[0,cut-b,random],strict=True):
            out[key+str(b)] = np.full((2,2),start,'<u2')
    return out


def oracle(first):
    return {f'Oracle{b}':np.full((2,2),first if b==4 else first//64*64,'<u2') for b in BUDGETS}


def fixtures():
    """Stale page has more absolute mass. Rising page moves when observations move."""
    table = np.zeros((2,2,2,8,192))
    table[:,:,:,5,21:25] = .1
    table[:,:,1,1,73:77] = .04
    for v,a,b in [(table,73,21),(np.roll(table,64,axis=-1),137,85)]:
        positions = addresses(v)
        for name,expected in [('Rise',a),('Third',a),('Mass',b),('Past',b)]:
            assert (positions[name+'4']==expected).all()
            assert (positions[name+'64']==expected//64*64).all()
    assert not any(choice.any() for choice in addresses(table*0).values())


def read(estimate,archive,addresses,b):
    """Only the nominated slice is fetched from the archive for each crossing."""
    assert len(estimate)==len(addresses)==len(archive)
    output = archive.new_zeros((len(estimate),2,2,*archive.shape[-2:]))
    for i,memory in enumerate(estimate):
        c = memory.size(1)
        output[i,:,:,:c] = memory[:,None]
        if not b:
            continue
        for m,l in np.ndindex(2,2):
            start = int(addresses[i,m,l])
            assert 0<=start<=c-b and (b==4 or (b==64 and start%64==0))
            output[i,m,l,start:start+b] = archive[i,m,start:start+b]
    return output


def logits(src,history,h,rows,verify=False):
    """History depends on the query, so it has both old and recent axes."""
    n = len(rows)
    if verify:
        # Assemble by explicit concatenation, iterating the three indices in reverse.
        x = torch.stack([torch.cat((history[i,m,l,:r['cut']],h[i,l,c,r['cut']:]))
                         for i,r in enumerate(rows) for c,l,m in np.ndindex(2,2,2)])
        z = codec.upper(src,x,span=1)
        z = torch.stack([z[8*i:8*i+8,r['target']-1:r['target']+3] for i,r in enumerate(rows)])
        return z.view(n,2,2,2,4,256).permute(0,3,2,1,4,5).contiguous()
    mask = torch.arange(h.size(-2),device=h.device)[None,:]<old.positions(rows,'cut',h.device)[:,None]
    x = torch.where(mask[:,None,None,None,:,None],history[:,:,:,None],h[:,None])
    z = codec.upper(src,x.flatten(0,3),span=1).view(n,8,h.size(-2),256)
    at = old.positions(rows,'target',h.device)[:,None]+torch.arange(4,device=h.device)-1
    return z.gather(2,at[:,None,:,None].expand(-1,8,-1,256)).view(n,2,2,2,4,256)


def get_history(name,estimate,archive,choices):
    if name=='Raw':
        return archive[:,:,None].expand(-1,-1,2,-1,-1)
    return read(estimate,archive,choices,budget(name))


@torch.no_grad()
def preflight(models,roots,rows,ids,reference):
    old.controls()
    fixtures()
    errors = []
    values = {key:[] for key in CONTROLS}
    for i in range(0,len(rows),2):
        batch,x = rows[i:i+2],ids[i:i+2]
        estimate,recent,archive = prompt(models,roots,x,batch)
        h = old.lower(models[0],x)
        errors.append(float((archive-old.earlier(h,batch)).abs().max()))
        for j,r in enumerate(batch):
            errors.append(float((h[j,:,:,r['cut']:r['target']]-recent[j][:,None]).abs().max()))
        if i==0:
            attn = max(probabilities(models[0],a,b,check=True)[1]
                       for a,b in zip(estimate,recent,strict=True))
        starts = np.stack([oracle(r['first'])['Oracle4'] for r in batch])
        for key in CONTROLS:
            states = get_history(key,estimate,archive,starts)
            z = logits(models[0],states,h,batch)
            values[key].append(old.score(z,x,batch))
    values = {k:np.concatenate(v) for k,v in values.items()}
    strict = {k:int(old.crosscheck(v)['strict'].sum()) for k,v in values.items()}
    assert strict==dict(Raw=94,Ordered=0,Oracle4=92)
    delta = max(float(abs(reference[k]-v).max()) for k,v in values.items())
    assert delta<=1e-6 and attn<=1e-5 and max(errors)<=1e-5
    obs = {('errors','identity'):(0,3),('errors','rows'):(0,len(rows)),
           ('max','suffix'):(max(errors),len(rows)),('errors','selectors'):(0,3),
           ('errors','strict'):(0,3),('max','reference'):(delta,sum(v.size for v in values.values())),
           ('max','attention'):(attn,2)}
    print('admission',strict,obs,flush=True)
    return dict(strict=strict,observations=common.observations(SPEC,obs))


def coverage(rows,starts,b,strict):
    """Score opened addresses only after making the decision and running the reader."""
    if not b:
        return None
    first = np.array([r['first'] for r in rows])[:,None,None]
    length = np.array([len(r['pair'][0]) for r in rows])[:,None,None]
    contains = (starts<=first)&(starts+b>=first+length)
    all_four = contains.all((1,2))
    return dict(total=int(contains.sum()),all_four=int(all_four.sum()),
                crossings=contains.sum(0).tolist(),any_four=int(contains.any((1,2)).sum()),
                strict_despite_miss=int((strict&~all_four).sum()),
                changes_with_recent=int((starts[:,:,0]!=starts[:,:,1]).sum()),
                distinct=int(len(np.unique(starts))))


def decision(scores):
    n = len(scores['Raw'])
    metrics = {k:old.metrics(v) for k,v in scores.items()}
    draws = np.random.default_rng(204).integers(0,n,(5000,n))
    contrasts = {}
    for b in BUDGETS:
        for method in ('Rise','Mass','Third'):
            for control in (*FIXED,'Past'):
                key,other = method+str(b),control+str(b)
                gap = metrics[key]['strict'].astype(float)-metrics[other]['strict']
                ci = np.percentile(gap[draws].mean(1),[2.5,97.5])
                contrasts[key+'-'+other] = dict(gain=float(gap.mean()),ci=ci.tolist())
    target,base = (old.summary(metrics[k]) for k in ('Rise4','Oracle4'))
    gain = all(contrasts['Rise4-'+k+'4']['ci'][0]>0 for k in (*FIXED,'Past'))
    checks = dict(count=target['strict']>=.8*base['strict'],
                  influence=target['memory']['median']>=.8*base['memory']['median'])
    status = 'negative' if not all(checks.values()) else ('success' if gain else 'inconclusive')
    return dict(decision=status,checks=dict(checks,gain=gain),contrasts=contrasts)


def cost(name,rows):
    """Per intervention and prompt. All counts exclude weights and the common recent states."""
    b = budget(name)
    method = name.removesuffix(str(b)) if b else name
    cut = np.array([r['cut'] for r in rows])
    t = np.array([r['target'] for r in rows])
    roots = cut//64 if name!='Raw' else cut*0
    raw = cut if name!='Ordered' else cut*0
    exact = cut if name=='Raw' else cut*0+b
    heads = (4 if method=='Third' else 8) if method in QUERY else 0
    provisional = int(heads==8)
    projection = {0:0,4:3,8:15}[heads]
    options = (cut-3 if b==4 else cut//64) if heads else cut*0
    # Each Ordered codec uses eight 256-wide positions in the attention block.
    # Nine encodes at write time, nine decodes on read, for every 64-token group.
    counts = dict(archive_bytes=raw*1024,root_bytes=roots*1024,
                  storage_bytes=(raw+roots)*1024,exact_read_bytes=exact*1024,
                  address_bytes=int(b>0)*2,read_bytes=(roots+exact)*1024+int(b>0)*2,
                  expanded=roots*64,ranked_spans=options,span_terms=options*b,
                  background_projection_macs=roots*9*65*256**2,
                  decode_projection_macs=roots*9*80*256**2,
                  background_head_pairs=roots*9*4*64,decode_head_pairs=roots*9*4*64,
                  router_projection_macs=projection*t*256**2,
                  query_causal_pairs=heads*(STEPS*t-STEPS*(STEPS-1)//2),
                  query_rectangle_pairs=heads*STEPS*t,
                  provisional_pairs=provisional*4*t*(t+1)//2,
                  cpu_signal_bytes=heads*2*cut*8)
    return {key:float(np.mean(value)) for key,value in counts.items()}


def protocol(rows,reader_width=old.WIDTH):
    """Actual batched protocol, one entire run. Verification repeats these passes."""
    n,w = len(rows),reader_width
    lower = 8*n  # 4 prompt variants padded after the boundary and 4 teacher-forced.
    upper = 8*n*len(ARMS)
    shared = cost('Rise4',rows)
    return dict(prompts=4*n,lower_sequences=lower,upper_sequences=upper,width=w,
                dense_head_pairs=int((upper+lower)*2*4*w*(w+1)//2),
                dense_projection_macs=int((24*(lower+upper)+upper)*256**2*w),
                encoded_roots=2*sum(r['cut']//64 for r in rows),
                decoded_roots=2*sum(r['cut']//64 for r in rows),
                query_rectangle_pairs=round(4*n*shared['query_rectangle_pairs']),
                provisional_pairs=round(4*n*shared['provisional_pairs']),
                router_projection_macs=round(4*n*shared['router_projection_macs']),
                cpu_signal_bytes=round(4*n*shared['cpu_signal_bytes']),
                routine_nlogn=False)


@torch.no_grad()
def main(mode,out,cache,archive,prior,recipient,phrases,fixture,reference,recursive,history):
    start = time.monotonic()
    info,models,roots,rows,ids,baseline = bind(history,cache,archive,prior,recipient,
                                              phrases,fixture,reference,recursive)
    out.mkdir(exist_ok=True,parents=True)
    gate = out/'setup.json'
    if mode=='preflight':
        write(gate,dict(info,**preflight(models,roots,rows,ids,baseline)))
        return
    verify = mode=='verify'
    setup = audit.load(gate)
    assert mode in ('run','verify') and all(setup[k]==v for k,v in info.items())
    assert setup['strict']==dict(Raw=94,Ordered=0,Oracle4=92)
    rng = np.random.default_rng(204)
    pieces,starts = {k:[] for k in ARMS},{k:[] for k in ARMS}
    traces = []
    for i in range(0,len(rows),2):
        batch,x = rows[i:i+2],ids[i:i+2]
        estimate,recent,archive_states = prompt(models,roots,x,batch)
        # Finish every autonomous choice before making any privileged references.
        choices = []
        for memory,local in zip(estimate,recent,strict=True):
            signal,_ = probabilities(models[0],memory,local)
            traces.append(signal)
            choices.append(dict(**addresses(signal),**fixed(memory.size(1),rng)))
        for choice,r in zip(choices,batch,strict=True):
            choice.update(oracle(r['first']))
        h = old.lower(models[0],x)
        for name in ARMS:
            address = np.stack([choice.get(name,np.zeros((2,2),'<u2')) for choice in choices])
            starts[name].append(address)
            states = get_history(name,estimate,archive_states,address)
            z = logits(models[0],states,h,batch,verify)
            assert z.isfinite().all()
            pieces[name].append(z.cpu().numpy())
    signals = common.persist(out/'signals.npz',dict(attention=np.concatenate(traces,-1)),verify)
    answers,stats = {},{}
    for name in ARMS:
        z = np.concatenate(pieces[name])
        pos = np.concatenate(starts[name])
        scores = old.score(torch.as_tensor(z,device=ids.device),ids,rows)
        np.testing.assert_allclose(scores,old.reference_scores(torch.from_numpy(z),rows),rtol=0,atol=1e-6)
        if name in baseline:
            np.testing.assert_allclose(scores,baseline[name],rtol=0,atol=1e-6)
        answers[name] = scores
        arrays = dict(logits=z,scores=scores,addresses=pos)
        saved = common.persist(out/(name+'.npz'),arrays,verify)
        values = old.crosscheck(scores)
        stats[name] = dict(old.summary(values),rows=saved,cost=cost(name,rows),
                           coverage=coverage(rows,pos,budget(name),values['strict']))
        print(name,stats[name]['strict'],stats[name]['memory'],stats[name]['coverage'],flush=True)
    obj = dict(setup=digest(gate),rows=rows,signals=signals,results=stats,
               protocol=protocol(rows),**decision(answers))
    common.done(out,obj,verify)
    print('seconds',round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
