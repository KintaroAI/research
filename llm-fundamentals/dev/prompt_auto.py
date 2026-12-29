"""F216. A prefix-funded burst of full reads after observing a capital."""
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import audit216
import prompt_retry as old
import search_reader as text
from crossed import sinusoid
from crossed_graph import digest, write

names, frozen = old.names, old.frozen
SPEC = frozen.HERE.parent/'tasks/00204-prompt-auto.json'
F189 = '70a7062065066c8265d8b915353923160c4c72019e5ad810409ee3e7542221ab'
F212 = '6ccf7e592defb252f45d6b10750ed822eac521bafe3ee74842e9d5fbc16fef86'
DELAYS = {'Auto':0,'Delay64':64,'Delay1':1}
ARMS = [('Dense','Base')]+[(b,a) for b in old.BASES for a in ('Base',*DELAYS)]
GAPS = {'medium':slice(0,128),'far':slice(128,256)}
NAME, T, N = old.T, old.search_transfer.T, old.search_transfer.N


def label(base,arm):
    return base if base=='Dense' else base+arm


def schedule(tokens,arm):
    """Each byte row alone determines its accepted starts.

    The jth event (one based) can first spend its credit at index
    2**floor((j-1)/2). Greedily take the first eligible byte at or
    beyond this and the previous burst. Later candidates cannot beat
    the first one. Reserve 3 slots per possible start, with -1 padding.
    """
    b,t = tokens.shape
    if t<1:
        raise ValueError('empty row')
    if arm=='Base' or t==1:
        return tokens.new_empty((b,0),dtype=torch.long)
    i = torch.arange(t,device=tokens.device)
    capital = (i>=256)&(tokens>=65)&(tokens<=90)
    events = torch.where(capital,i,t)
    prev = i.new_full((b,1),-3)
    starts = []
    for j in range(2*(t-1).bit_length()):
        begin = (prev+3).clamp_min(1<<(j//2))
        prev = events.masked_fill(i<begin,t).amin(1,keepdim=True)
        starts.append(prev)
    pos = torch.cat(starts,1).unsqueeze(-1)+DELAYS[arm]+i.new_tensor([0,1,2])
    return pos.masked_fill(pos>=t,-1).flatten(1)


def access(z,context,pos,direct=False):
    """Replace only the selected query outputs. Read this layer's own K/V."""
    if pos.size(1)==0:
        return context
    b,t,h,_,d = z.shape
    q,k,v = z.transpose(1,2).unbind(3)
    if direct:
        out = context.clone()
        for row,slots in enumerate(pos.tolist()):
            for j in slots:
                if j>=0:
                    scores = (q[row,:,j,None,:].double()*k[row,:,:j+1]).sum(-1)/math.sqrt(d)
                    out[row,j] = (scores.softmax(-1)[...,None]*v[row,:,:j+1]).sum(1).flatten()
        return out
    # Charge all slots. Dummy queries read only index zero and are written
    # to distinct discarded destinations, avoiding duplicate scatter indices.
    width = pos.size(1)
    j = pos.clamp_min(0)
    q = q.gather(2,j[:,None,:,None].expand(b,h,width,d))
    valid = torch.arange(t,device=z.device)<=j[:,:,None]
    y = F.scaled_dot_product_attention(q,k,v,attn_mask=valid[:,None]).transpose(1,2).flatten(2)
    target = torch.where(pos>=0,pos,t+torch.arange(width,device=z.device))
    out = F.pad(context,(0,0,0,width))
    out.scatter_(1,target[:,:,None].expand_as(y),y)
    return out[:,:t]


class Reader:
    """No request, target, scoring index or example metadata in this API."""
    def __init__(self,model,base,arm,direct=False):
        if (base,arm) not in ARMS:
            raise ValueError((base,arm))
        self.model,self.base,self.arm,self.direct = model,base,arm,direct

    def __call__(self,tokens,erase=False):
        assert not erase
        self.positions = schedule(tokens,self.arm)
        if self.base=='Dense':
            return self.model(tokens)
        m = self.model
        x = m.embed(tokens)+sinusoid(m.width,tokens.device)[:tokens.size(1)]
        for layer in m.layers:
            z = layer.qkv(layer.norm1(x)).unflatten(-1,(-1,3,64))
            y = access(z,old.cheap(z,self.base),self.positions,self.direct)
            x = x+layer.out(y)
            x = x+layer.down(F.gelu(layer.up(layer.norm2(x)),approximate='tanh'))
        return F.linear(m.norm(x),m.embed.weight)


def bind(cache,archive,prior,recall,transfer,retry):
    meta,_,cases = old.bind(cache,archive,prior,recall)
    assert frozen.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    assert digest(transfer/'verified.json')==F189 and digest(retry/'verified.json')==F212
    record,other = (frozen.load(p/'verified.json') for p in (retry,transfer))
    assert record['setup']==digest(retry/'setup.json') and other['setup']==digest(transfer/'setup.json')
    setup = frozen.load(retry/'setup.json')
    assert all(setup[k]==v for k,v in meta.items())
    check = frozen.load(transfer/'setup.json')
    assert check['weights']==meta['weights'] and check['inputs']==frozen.STREAM
    assert check['code']==frozen.sources(*check['code'])
    for s in names.SEEDS:
        for a in ('Full','Key'):
            assert digest(transfer/f'{s}-{a}.npy')==other['seeds'][str(s)]['arms'][a]['sha']
    meta.update(retry_spec=meta['spec_sha256'],spec_sha256=digest(SPEC),
                selection=digest(prior/'setup.json'),transfer=F189,retry=F212)
    meta['code'].update(frozen.sources('prompt_auto','audit216'))
    raw = frozen.inputs(cache,archive,'report')[256*T:288*T+1]
    windows = torch.as_tensor(raw,device='cuda',dtype=torch.long).unfold(0,T+1,T)
    assert windows.shape==(N,T+1)
    return meta,cases,windows,record['results']


def score_names(reader,rows,ids,verify=False):
    """Natural log probability per candidate byte. Pad absent fourth bytes with zero."""
    parts,trace = [],[]
    for i in range(0,len(rows),2):
        unit = rows[i:i+2]
        x = ids[i:i+2].flatten(0,2).long()
        logits = reader(x)
        trace.append(reader.positions)
        j = torch.arange(len(x),device=x.device)[:,None]
        start = x.new_tensor([r['target'] for r in unit]).repeat_interleave(4)[:,None]
        width = x.new_tensor([len(r['pair'][0]) for r in unit]).repeat_interleave(4)[:,None]
        off = torch.arange(4,device=x.device)
        pos = (start+off).clamp_max(x.size(1)-1)
        z = logits[j,pos-1].double()
        target = x[j,pos]
        if verify:
            raw = z.cpu().numpy()
            value = np.take_along_axis(raw,target.cpu().numpy()[:,:,None],axis=2).squeeze(-1)
            lp = torch.from_numpy(value-np.logaddexp.reduce(raw,axis=-1))
            valid = (off<width).cpu()
        else:
            lp = z.log_softmax(-1).gather(-1,target[:,:,None]).squeeze(-1)
            valid = off<width
        parts.append(lp.masked_fill(~valid,0).view(-1,2,2,4))
    return torch.cat(parts).cpu().numpy(),torch.cat(trace).cpu().numpy()


def score_text(reader,windows,verify=False):
    scores,trace = [],[]
    for w in windows:
        z = reader(w[None,:-1])[0]
        trace.append(reader.positions)
        y = w[1:]
        if verify:
            raw = z.double()
            loss = (torch.logsumexp(raw,-1)-raw.gather(-1,y[:,None]).squeeze(-1))/math.log(2)
            scores.append(torch.stack((loss,z.argmax(-1)!=y),-1))
        else:
            scores.append(text.score(z,y))
    return torch.stack(scores).cpu().numpy(),torch.cat(trace).cpu().numpy()


def schedules(cases,windows):
    data = dict(names=cases[1].flatten(0,2),text=windows[:,:-1])
    return {key+'_'+a:schedule(x,a).cpu().numpy() for key,x in data.items() for a in DELAYS}


def admission(archive,transfer,cases,windows,previous):
    rows,ids = cases
    errors = 0
    routes = schedules(cases,windows)
    for task,x in [('names',ids.flatten(0,2)),('text',windows[:,:-1])]:
        raw = x.cpu().numpy()
        for a,delay in DELAYS.items():
            expected = audit216.online(raw,delay)
            errors+=int(np.any(expected!=routes[task+'_'+a],axis=1).sum())
    # Both same- and different-initial pilots. Change bytes before, during
    # and beyond a burst, including all the right padding.
    index = [next(i for i,r in enumerate(rows) if (r['pair'][0][0]==r['pair'][1][0])==same)
             for same in (False,True)]
    small = [rows[i] for i in index]
    x = ids[index]
    tokens = x.flatten(0,2).long()
    cut = tokens.new_tensor([r['target'] for r in small]).repeat_interleave(4)[:,None]
    mismatch = 0
    minimum,delta,ordinary,tests,loss = [],[],[],[],[]
    for seed in names.SEEDS:
        m = frozen.frozen(archive,seed)
        for base,a in ARMS:
            model = Reader(m,base,a)
            w = windows[0]
            z = model(w[None,:-1])[0]
            loss.append(text.check_score(z,w[1:]))
            if a=='Base':
                if base!='Local':
                    ref = 'Full' if base=='Dense' else 'Key'
                    old_scores = np.load(transfer/f'{seed}-{ref}.npy')[0,:,0]
                    ordinary.append(abs(text.score(z,w[1:])[:,0].cpu().numpy()-old_scores).max())
                score = score_names(model,rows,ids)[0].sum(-1)/math.log(2)
                baseline = np.asarray(previous[str(seed)][label(base,a)]['scores'])
                mismatch+=int((old.src.pairs(score)!=old.src.pairs(baseline)).sum())
                delta.append(abs(score-baseline).max())
                if base=='Dense':
                    minimum.append(old.src.pairs(score[:128]).sum())
                continue
            original = model(tokens)
            assert (model.positions>=0).any(1).all()
            direct = Reader(m,base,a,True)(tokens)
            future = 0.
            changed = math.inf
            for offset in (0,1,2,3,4):
                before = torch.arange(NAME,device=tokens.device)<cut+offset
                edit = torch.where(before,tokens,torch.where(tokens==65,66,65))
                diff = (original-model(edit)).abs()
                future = max(future,float(diff[before].max()))
                changed = min(changed,float(diff[~before].max()))
            s = score_names(model,small,x)[0].sum(-1)/math.log(2)
            check = names.audit.log_scores(model,small,x.cpu().numpy(),False,'cuda')
            tests.append((changed,future,float((direct-original).abs().max()),abs(s-check).max()))
    effect,causal,match,lp = np.asarray(tests).T
    obs = [(errors,3168),(mismatch,1536),(min(minimum),2),(max(delta),1536),(max(ordinary),4),
           (min(effect),12),(max(causal),12),(max(match),12),(max(lp),12),(max(loss),18)]
    spec = frozen.load(SPEC)
    return [dict(metric=g['metric'],group=g['group'],value=float(v),count=n)
            for g,(v,n) in zip(spec['input']+spec['control']+spec['measurement'],obs,strict=True)]


def groups(rows):
    family = np.array(['/'.join(r['pair']) for r in rows])
    same = np.array([r['pair'][0][0]==r['pair'][1][0] for r in rows])
    return {'all':np.ones(len(rows),bool),'same':same,'different':~same,
            **{p:family==p for p in sorted(set(family))}}


def names_by_gap(lp,rows):
    bits = lp/math.log(2)
    total = lp.sum(-1)/math.log(2)
    distinguishing = [next(i for i,(a,b) in enumerate(zip(*r['pair'],strict=True)) if a!=b)
                      for r in rows]
    outputs = {}
    for key,sel in groups(rows).items():
        def hits(scores):
            return int(old.src.pairs(scores[sel]).sum())
        scores = total[sel]
        influence = (scores[:,0,0]-scores[:,0,1]+scores[:,1,1]-scores[:,1,0])/2
        outputs[key] = dict(n=len(scores),both=hits(total),initial=hits(bits[...,0]),
                            suffix=hits(bits[...,1:].sum(-1)),
                            distinguishing=hits(bits[np.arange(len(rows)),:,:,distinguishing]),
                            median=float(np.median(influence)),
                            correct_bits=float(-scores.diagonal(axis1=1,axis2=2).mean()),
                            wrong_bits=float(-scores[:,:,::-1].diagonal(axis1=1,axis2=2).mean()),
                            initial_bits=float(-bits[sel,:,:,0].diagonal(axis1=1,axis2=2).mean()))
    assert outputs['all']['both']==names.measure(total,rows)['both']
    return outputs


def text_groups(tokens,auto):
    n,t = tokens.shape
    idx = np.full((n,t),-1)
    for off in range(3):
        pos = auto[:,off::3]
        i,j = np.where(pos>=0)
        idx[i,pos[i,j]] = off
    eligible = (tokens>=65)&(tokens<=90)&(np.arange(t)>=256)
    return dict(all=np.ones((n,t),bool),automatic=idx>=0,remaining=idx<0,
                afterCapital=idx==0,afterOne=idx==1,afterTwo=idx==2,
                eligible=eligible,unselected=eligible&(idx!=0))


def ordinary(raw,masks):
    def metrics(x):
        if len(x)==0:
            return dict(n=0,bpb=None,error=None)
        bpb,error = x.mean(0,dtype=np.float64).tolist()
        return dict(n=len(x),bpb=bpb,error=error)
    return {key:metrics(raw[sel]) for key,sel in masks.items()}


def routine(t):
    work = {'Dense':dict(allocated=t*t,legal=t*(t+1)//2),
            **{b:old.routine(b,t) for b in old.BASES}}
    # F189 Key builds dyadic levels and rescans all raw vectors once per
    # level with rejected groups. Each group keeps one exceptional key.
    levels = t.bit_length()-5
    work['Search'].update(key_distance_vectors=t*(levels-2),
                          tree_mean_inputs=t+sum(t//(32<<i) for i in range(levels-1)))
    cap = 2*(t-1).bit_length()
    return dict(t=t,kv_fp32_bytes_all_layers=4*2*t*256*4,regular=work,
                gated=dict(bytes_tested=t,candidate_slots=t*cap,max_starts=cap,
                           queries=3*cap,allocated=3*cap*t))


def counts(pos,auto,t,rows=None):
    """Totals per group. Paired-name counts use one of four identical traces."""
    opening = auto[:,::3]>=0
    active = pos>=0
    prefix = np.where(active,pos+1,0)
    out = dict(n=len(pos),accepted=int(opening.sum()),reads=int(active.sum()),
               legal=int(prefix.sum()),allocated=pos.size*t,
               dropped=int(3*opening.sum()-active.sum()))
    if rows is not None:
        start = np.array([r['target'] for r in rows])[:,None]
        stop = start+np.array([len(r['pair'][0]) for r in rows])[:,None]
        useful = active&(pos<stop-1)
        direct = useful&(pos>=start-1)
        out.update(causal_reads=int(useful.sum()),causal_pairs=int(prefix[useful].sum()),
                   padding=int((pos>=stop).sum()),unscored_final=int((pos==stop-1).sum()),
                   scored=int(direct.sum()),initial=int((pos==start-1).sum()),
                   starts_at_target=int((pos[:,::3]==start).sum()),
                   suffix_complete=int((((pos>=start)&direct).sum(1)==(stop-start-1).ravel()).sum()))
        assert out['reads']==out['padding']+out['unscored_final']+out['causal_reads']
    return out


def work(rows,paths):
    out = {'names':routine(NAME),'text':routine(T)}
    for task,t in [('names',NAME),('text',T)]:
        traces = {a:paths[task+'_'+a] for a in DELAYS}
        for a,pos in traces.items():
            if task=='names':
                auto = traces['Auto'][::4]
                np.testing.assert_array_equal(pos,np.repeat(pos[::4],4,axis=0))
                out[task][a] = {k:counts(pos[::4][sl],auto[sl],t,rows[sl]) for k,sl in GAPS.items()}
            else:
                out[task][a] = counts(pos,traces['Auto'],t)
    auto = paths['text_Auto'][:,::3]
    out['text']['starts_per_quarter'] = np.bincount(auto[auto>=0]//(T//4),minlength=4).tolist()
    out['text']['exhausted_rows'] = int((auto[:,-1]>=0).sum())
    return out


def decide(results,raw,rows,previous):
    medium = GAPS['medium']
    different = groups(rows[medium])['different']
    assert different.sum()==43 and len(different)==128
    draws = np.random.default_rng(216).integers(0,128,(5000,128))
    starts = {}
    for seed,record in results.items():
        def wins(label):
            return old.src.pairs(raw[seed][label][medium])
        def compare(base):
            hit = wins(base+'Auto')
            late = old.src.pairs(np.asarray(previous[seed][base+'Late']['scores'])[medium])
            def bpb(arm):
                return record[base+arm]['text']['all']['bpb']
            item = dict(late=int(late.sum()),late_different=int(late[different].sum()),
                        matched_late=int((hit*late).sum()),reached=int(hit.sum()),
                        different=int(hit[different].sum()),delta_bpb=bpb('Auto')-bpb('Base'))
            for a in ('Base','Delay64','Delay1'):
                diff = hit-wins(base+a)
                item[a] = dict(gain=float(diff.mean()),different=int(diff[different].sum()),
                               added=int((diff>0).sum()),lost=int((diff<0).sum()),
                               ci=np.percentile(diff[draws].mean(1),[2.5,97.5]).tolist())
            item['passed'] = bool(hit.sum()>=.8*late.sum() and
                hit[different].sum()>=.75*late[different].sum() and item['delta_bpb']<=.005 and
                all(item[a]['ci'][0]>0 and item[a]['different']>0 for a in ('Base','Delay64')))
            return item
        starts[seed] = {b:compare(b) for b in old.BASES}
    successes = sum(d['Local']['passed'] for d in starts.values())
    return dict(starts=starts,decision=('negative','inconclusive','success')[successes])


def timed(call):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = call()
    torch.cuda.synchronize()
    return result,dict(seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)


def trial(model,base,arm,cases,windows,paths,masks,path,saved):
    rows,ids = cases
    reader = Reader(model,base,arm)
    replay = saved is not None
    if not replay:
        reader(ids[:2].flatten(0,2).long())
    (lp,name_trace),timing = timed(lambda:score_names(reader,rows,ids,replay))
    if not replay:
        reader(windows[:1,:-1])
    (bits,text_trace),clock = timed(lambda:score_text(reader,windows,replay))
    for task,trace in [('names',name_trace),('text',text_trace)]:
        if arm=='Base':
            assert trace.shape[1]==0
        else:
            np.testing.assert_array_equal(trace,paths[task+'_'+arm])
    assert lp.shape==(256,2,2,4) and bits.shape==(N,T,2)
    assert np.isfinite(lp).all() and np.isfinite(bits).all()
    if replay:
        assert digest(path)==saved['sha']
        with np.load(path) as src:
            np.testing.assert_allclose(lp,src['letters'],atol=1e-6,rtol=0)
            np.testing.assert_allclose(bits[:,:,0],src['text'][:,:,0],atol=.0001,rtol=0)
            np.testing.assert_array_equal(bits[:,:,1],src['text'][:,:,1])
            lp,bits = src['letters'],src['text']
        timing,clock = saved['names_timing'],saved['text_timing']
    else:
        np.savez(path,letters=lp,text=bits)
    item = {k:names_by_gap(lp[sl],rows[sl]) for k,sl in GAPS.items()}
    item.update(names_timing=timing,text_timing=clock,text=ordinary(bits,masks),sha=digest(path))
    return item,lp.sum(-1)/math.log(2)


def admitted(setup):
    spec = frozen.load(SPEC)
    for row,gate in zip(setup['observations'],spec['input']+spec['control']+spec['measurement'],strict=True):
        assert (row['metric'],row['group'])==(gate['metric'],gate['group'])
        v,k = row['value'],gate['limit']
        assert row['count']>=gate['min_count'] and math.isfinite(v)
        assert {'==':v==k,'>=':v>=k,'<=':v<=k}[gate['op']]


@torch.inference_mode()
def main(mode,out,cache,archive,prior,recall,transfer,retry):
    if not __debug__:
        raise RuntimeError('checks required')
    meta,(rows,ids),windows,previous = bind(cache,archive,prior,recall,transfer,retry)
    cases = rows,ids.cuda()
    out.mkdir(exist_ok=True,parents=True)
    gate = out/'setup.json'
    if mode=='preflight':
        obs = admission(archive,transfer,cases,windows,previous)
        print(obs)
        write(gate,dict(**meta,observations=obs))
        return
    assert mode in ('run','verify')
    setup = frozen.load(gate)
    assert all(setup[k]==v for k,v in meta.items())
    admitted(setup)
    replay = mode=='verify'
    saved = frozen.load(out/'scores.json') if replay else None
    paths = schedules(cases,windows)
    trace_path = out/'routes.npz'
    if replay:
        with np.load(trace_path) as f:
            for key,value in paths.items():
                np.testing.assert_array_equal(value,f[key])
    else:
        np.savez(trace_path,**paths)
    masks = text_groups(windows[:,:-1].cpu().numpy(),paths['text_Auto'])
    results,raw = {},{}
    for seed in names.SEEDS:
        model = frozen.frozen(archive,seed)
        s = str(seed)
        results[s],raw[s] = {},{}
        for base,a in ARMS:
            tag = label(base,a)
            prior_run = saved['results'][s][tag] if replay else None
            item,score = trial(model,base,a,cases,windows,paths,masks,out/f'{s}-{tag}.npz',prior_run)
            results[s][tag],raw[s][tag] = item,score
            print(s,tag,item['medium']['all']['both'],item['medium']['different']['both'],
                  item['far']['all']['both'],round(item['text']['all']['bpb'],6),flush=True)
    report = dict(setup=digest(gate),traces=digest(trace_path),work=work(rows,paths),results=results,
                  summary=decide(results,raw,rows,previous))
    if replay:
        assert saved==report
    write(out/('verified.json' if replay else 'scores.json'),report)
    print(mode,report['summary'])


if __name__=='__main__':
    with names.normalized(capacity=NAME):
        main(sys.argv[1],*map(Path,sys.argv[2:]))
