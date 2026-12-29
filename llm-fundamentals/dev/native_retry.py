"""F219. Ask a native Key reader to reopen raw K/V at a few queries."""
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import audit219
import branch_long as old
import branch_tree
import crossed
from crossed_graph import digest, write
import prompt_auto as scoring
import prompt_retry as retry
import search_routes as files

names = old.names
SPEC = files.HERE.parent/'tasks/00207-native-retry.json'
F202 = 'ee78ab36dc698c751b7c45d763c27f8719a1b025d6e7cc000054570f814a779b'
T, WINDOW = 8192,640
# Start relative to the request, first layer to replace (zero based).
OPEN = {'Ask4':(0,0),'Stale4':(-64,0),'Late4':(1,0),'Last4':(0,3),'WideLast4':(0,3)}
ARMS = ('Dense','Base',*OPEN,'KeyDense')
GAPS = {'medium':slice(0,128),'far':slice(128,256)}


def wide(z,context,starts,direct=False):
    """Four 640-key suffixes. Gather their union once with a per-query mask."""
    b,t,h,_,d = z.shape
    q,k,v = z.transpose(1,2).unbind(3)
    if direct:
        answer = context.clone()
        for i,start in enumerate(starts.tolist()):
            for j in range(start,start+4):
                lo = max(0,j+1-WINDOW)
                logits = (q[i,:,j,None,:].double()*k[i,:,lo:j+1]).sum(-1)/math.sqrt(d)
                answer[i,j] = (logits.softmax(-1)[...,None]*v[i,:,lo:j+1]).sum(1).flatten()
        return answer
    pos = starts[:,None]+torch.arange(4,device=z.device)
    keys = starts[:,None]+torch.arange(1-WINDOW,4,device=z.device)
    diff = pos[:,:,None]-keys[:,None,:]
    valid = (keys[:,None,:]>=0)&(diff>=0)&(diff<WINDOW)
    def take(x,idx):
        return x.gather(2,idx[:,None,:,None].expand(b,h,-1,d))
    ix = keys.clamp_min(0)
    y = F.scaled_dot_product_attention(take(q,pos),take(k,ix),take(v,ix),attn_mask=valid[:,None])
    y = y.transpose(1,2).flatten(2)
    return context.scatter(1,pos[:,:,None].expand_as(y),y)


class Reader:
    """A request gives one position per story, identical across four continuations."""
    def __init__(self,model,arm,signals=(),direct=False):
        if arm not in ARMS or model.order is not None or model.inv is not None:
            raise ValueError('expected a full-width F202 reader and a known policy')
        if arm!='Dense' and getattr(model,'branch_arm',None)!='Key':
            raise ValueError('missing native Key operator')
        if arm=='Dense' and model.kind!='dense':
            raise ValueError('wrong matched control')
        self.model,self.arm,self.direct = model,arm,direct
        self.index = 0
        if arm in OPEN:
            offset,self.layer = OPEN[arm]
            starts = [s+offset for s in signals]
            if not starts or min(starts)<0 or max(starts)+4>T:
                raise ValueError('request outside stream')
            self.starts = torch.tensor(starts,device=model.embed.weight.device).repeat_interleave(4)

    def __call__(self,tokens,erase=False):
        b,t = tokens.shape
        assert not erase
        self.positions = tokens.new_empty((b,0))
        m = self.model
        if self.arm in ('Dense','Base'):
            return m(tokens)
        if self.arm in OPEN:
            begin = self.starts[self.index:self.index+b]
            self.index+=b
            assert len(begin)==b
            self.positions = begin[:,None]+torch.arange(4,device=tokens.device)
        x = m.embed(tokens)+crossed.sinusoid(m.width,tokens.device)[:t]
        for i,layer in enumerate(m.layers):
            if self.arm=='KeyDense':
                x = crossed.Layer.forward(layer,x,'dense')
                continue
            if i<self.layer:
                x = layer(x,'tree')
                continue
            # Use the normal hooked projections and unaltered native operation.
            projected = layer.qkv(layer.norm1(x))
            context = branch_tree.attend(projected,'Key')
            z = projected.unflatten(-1,(-1,3,64))
            if self.arm=='WideLast4':
                y = wide(z,context,begin,self.direct)
            else:
                y = retry.access(z,context,begin,4,self.direct)
            x = x+layer.out(y)
            x = x+layer.down(F.gelu(layer.up(layer.norm2(x)),approximate='tanh'))
        return F.linear(m.norm(x),m.embed.weight)


def signals(rows):
    return [r['target']-1 for r in rows]


def restore(root,seed,arm,setup):
    name = f'{arm}-{seed}'
    fit = files.load(root/(name+'.json'))
    scores = files.load(root/(name+'-scores.json'))
    checked = files.load(root/(name+'-verified.json'))
    path = root/(name+'-resume.pt')
    sha = digest(path)
    assert sha==fit['resume_sha']==scores['checkpoint']==checked['checkpoint']
    assert digest(root/(name+'-scores.json'))==checked['saved']
    assert name==scores['name']==checked['name']
    assert fit['arm']==arm and fit['seed']==seed
    assert fit['source']==setup['source'] and fit['draw_sha']==setup['draws'][str(seed)]
    assert [v['step'] for v in fit['validation']]==[0,*old.pilot.CHECKS,*old.CHECKS]
    assert len(fit['trace'])==len(fit['elapsed'])==1000
    assert fit['seconds']==checked['seconds']==scores['seconds']
    np.testing.assert_allclose(checked['intact']['scores'],scores['intact']['scores'],rtol=0,atol=1e-6)
    state = torch.load(path,map_location='cpu',weights_only=True)
    assert all(fit[k]==v for k,v in state['info'].items())
    m = old.op.model(arm,seed)
    m.load_state_dict(state['model'])
    assert len(state['optimizer'])==len(list(m.parameters()))
    assert all(int(v['step'])==100000 for v in state['optimizer'])
    assert sum(p.numel() for p in m.parameters())==3215872
    assert all(p.dtype==torch.float32 for p in m.parameters())
    assert len(m.layers)==4 and all(len(l.qkv._forward_hooks)==1 for l in m.layers)
    if arm=='Key':
        assert all(l.forward.__func__ is branch_tree._forward and l.branch_arm=='Key' for l in m.layers)
    identity = dict(weights=sha,fit=digest(root/(name+'.json')),scores=checked['saved'],
                    verification=digest(root/(name+'-verified.json')))
    return identity,m.eval().requires_grad_(False),scores['intact']


def bind(prior,recall,root):
    assert files.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    assert torch.cuda.device_count()==1 and '4090' in torch.cuda.get_device_name()
    assert torch.are_deterministic_algorithms_enabled() and torch.get_float32_matmul_precision()=='highest'
    assert names.probe.T==names.audit.WIDTH==T
    assert digest(root/'setup.json')==F202
    config = files.load(root/'setup.json')
    assert config['spec_sha256']==digest(old.SPEC) and config['torch']==str(torch.__version__)
    assert files.load(old.SPEC)['plan_sha256']==digest(old.SPEC.with_suffix('.md'))
    assert config['prior']==digest(prior/'verified.json') and config['recall']==digest(recall/'verified.json')
    past = files.load(recall/'verified.json')
    info = files.load(recall/'setup.json')
    assert past['setup']==digest(recall/'setup.json') and info['selection']==config['prior']
    assert info['inputs']==names.INPUT and info['capacity']==T
    for code in (config['source'],config['sources'],info['code']):
        assert code==files.sources(*code)
    source = files.sources(*config['source'],*config['sources'],*info['code'],
                           'normalized_cost','search_routes','native_retry','audit219',
                           'prompt_retry','prompt_auto','audit216','span_probe')
    all_rows,x = names.fixtures(prior)
    rows,ids = all_rows[256:512],x[256:512]
    assert ids.shape==(256,2,2,T) and all(r['target']+4<=2048 for r in rows)
    assert sum(a[0]!=b[0] for a,b in (r['pair'] for r in rows[:128]))==43
    metadata,readers,saved = {},{},{}
    for seed in old.SEEDS:
        assert old.CARDS[seed] in config['cards'][str(seed)]['name']
        earlier = np.array(past['fits'][f'Dense-{seed}']['scores'])[names.MAIN]
        assert names.measure(earlier,rows[:128])['both']==info['medium'][f'Dense-{seed}']['both']>=80
        readers[seed],saved[seed] = {},{}
        for arm in ('Dense','Key'):
            name = f'{arm}-{seed}'
            identity,m,result = restore(root,seed,arm,config)
            metadata[name] = identity
            readers[seed][arm] = m
            scores = np.asarray(result['scores'])
            assert result['measure']==names.measure(scores,rows[:128])
            saved[seed][arm] = scores
    evidence = dict(spec_sha256=digest(SPEC),training=F202,checkpoints=metadata,
                    recall=config['recall'],prior=config['prior'],selection=digest(prior/'setup.json'),
                    code=source,device=old.op.cost.device(torch.cuda.get_device_name()),torch=str(torch.__version__))
    return evidence,readers,saved,rows,ids.cuda()


def drift(score,reference):
    delta = abs(score-reference)
    return dict(maximum=float(delta.max()),mean=float(delta.mean()),
                flips=int(np.sum(retry.src.pairs(score)!=retry.src.pairs(reference))),
                both=int(retry.src.pairs(score).sum()))


def admission(readers,saved,rows,ids):
    checks,full,exact,archive = [],[],[],{}
    for seed,models in readers.items():
        for arm,m in models.items():
            raw = names.probe.score(m,rows[:128],ids[:128])
            archive[f'{arm}-{seed}'] = drift(raw,saved[seed][arm])
        dense = old.op.model('Dense',seed).eval().requires_grad_(False)
        dense.load_state_dict(models['Key'].state_dict())
        for sl in GAPS.values():
            ix = [next(j for j in range(sl.start,sl.stop)
                       if (rows[j]['pair'][0][0]==rows[j]['pair'][1][0])==same) for same in (True,False)]
            unit = [rows[i] for i in ix]
            x = ids[ix]
            tokens = x.flatten(0,2).long()
            cut = tokens.new_tensor(signals(unit)).repeat_interleave(4)[:,None]+1
            for a in ARMS:
                m = models['Dense' if a=='Dense' else 'Key']
                def reader(direct=False):
                    return Reader(m,a,signals(unit),direct)
                z = reader()(tokens)
                if a=='KeyDense':
                    full.append(float((z-dense(tokens)).abs().max()))
                if a in OPEN:
                    direct = reader(True)(tokens)
                    # At and before the scored positions the altered state is
                    # nearer than one block, outside any later key tournament.
                    before = torch.arange(T,device=tokens.device)<cut+4
                    exact.append(float((z-direct).abs()[before].max()))
                unseen = 0.
                effect = math.inf
                for j in range(4):
                    mask = torch.arange(T,device=tokens.device)<cut+j
                    edit = torch.where(mask,tokens,(tokens+113)%256)
                    diff = (z-reader()(edit)).abs()
                    unseen = max(unseen,float(diff[mask].max()))
                    effect = min(effect,float(diff[~mask].max()))
                lp = scoring.score_names(reader(),unit,x)[0]
                reference = names.audit.log_scores(reader(),unit,x.cpu().numpy(),False,'cuda')
                checks.append((effect,unseen,abs(lp.sum(-1)/math.log(2)-reference).max()))
    altered,early,error = np.asarray(checks).T
    first,second = [[archive[f'{a}-{s}'] for a in ('Dense','Key')] for s in old.SEEDS]
    obs = [(0,len(archive)),(sum(v['flips'] for v in first),256),(max(v['maximum'] for v in first),256),
           (max(v['flips'] for v in second),2),(max(v['mean'] for v in second),2),
           (min(archive[f'Dense-{s}']['both'] for s in old.SEEDS),2),(min(altered),32),
           (max(full),4),(max(early),32),(max(exact),20),(max(error),32)]
    spec = files.load(SPEC)
    print('Baseline checks',archive,flush=True)
    observations = [dict(metric=g['metric'],group=g['group'],value=float(v),count=n)
                    for g,(v,n) in zip(spec['input']+spec['control']+spec['measurement'],obs,strict=True)]
    return dict(archive=archive,observations=observations)


def describe(lp,rows):
    stats = scoring.names_by_gap(lp,rows)
    for key,sel in scoring.groups(rows).items():
        suffix = -lp[sel,:,:,1:].sum(-1)/math.log(2)
        stats[key].update(suffix_bits=float(suffix.diagonal(axis1=1,axis2=2).mean()),
                          wrong_suffix_bits=float(suffix[:,:,::-1].diagonal(axis1=1,axis2=2).mean()))
    return stats


def decision(raw):
    draws = np.random.default_rng(219).integers(0,128,(5000,128))
    starts = {}
    for s,record in raw.items():
        wins = {a:retry.src.pairs(x[:128]) for a,x in record.items()}
        ask,dense = wins['Ask4'],wins['Dense']
        assert dense.sum()>=80
        item = dict(ask=int(ask.sum()),dense=int(dense.sum()),fraction=float(ask.sum()/dense.sum()),
                    dense_recovered=int((ask*dense).sum()))
        for a in ('Base','Stale4','Late4','Last4','WideLast4','KeyDense','Dense'):
            diff = ask-wins[a]
            item[a] = dict(added=int((diff>0).sum()),lost=int((diff<0).sum()),
                           gain=float(diff.mean()),ci=np.percentile(diff[draws].mean(1),[2.5,97.5]).tolist())
        item['passed'] = item['fraction']>=.8 and min(item[a]['ci'][0] for a in ('Base','Stale4'))>0
        starts[s] = item
    ok = all(item['passed'] for item in starts.values())
    return dict(starts=starts,decision='success' if ok else 'negative')


def work(rows):
    """One head in one layer, except the stated full FP32 cache requirement."""
    m = T//128
    n = (m-1).bit_length()
    empty = 128**2+256*sum(min(1+(1<<level),m) for level in range(n))
    key = dict(legal_with_zeros=T*(128+2*n)+m*128*129//2,empty=empty,
               allocated=T*(256+2*n),leaf_distances=(m-2)*128,merge_slots=m*(n-1)*2)
    out = dict(Key=key,Dense=dict(legal=T*(T+1)//2,allocated=T*T),kv_fp32_bytes_all_layers=T*4*256*2*4)
    for a,(offset,first) in OPEN.items():
        width = WINDOW if a=='WideLast4' else T
        slots = 4*(WINDOW+3 if a=='WideLast4' else T)
        out[a] = dict(layers=4-first,allocated=slots)
        for k,sl in GAPS.items():
            counts = [sum(min(width,r['target']+offset+j) for j in range(4)) for r in rows[sl]]
            out[a][k] = float(np.mean(counts))
    return out


def trial(model,arm,rows,ids,path,saved):
    def prepare(unit):
        return Reader(model,arm,signals(unit) if arm in OPEN else ())
    if saved is None:
        prepare(rows[:2])(ids[:2].flatten(0,2).long())
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        letters,positions = scoring.score_names(prepare(rows),rows,ids)
        torch.cuda.synchronize()
        timing = dict(seconds=time.perf_counter()-begin,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        np.savez(path,letters=letters,positions=positions)
    else:
        assert digest(path)==saved['sha']
        lp,trace = audit219.replay(prepare(rows),rows,ids)
        with np.load(path) as stored:
            letters,positions = stored['letters'],stored['positions']
        np.testing.assert_allclose(lp,letters,rtol=0,atol=1e-6)
        np.testing.assert_array_equal(trace,positions)
        timing = saved['timing']
    assert letters.shape==(256,2,2,4) and np.isfinite(letters).all()
    audit219.schedule(positions,rows,arm)
    stats = {k:describe(letters[sl],rows[sl]) for k,sl in GAPS.items()}
    return dict(**stats,timing=timing,sha=digest(path)),letters.sum(-1)/math.log(2)


@torch.inference_mode()
def main(mode,out,prior,recall,root):
    if not __debug__:
        raise RuntimeError('checks required')
    evidence,readers,saved,rows,ids = bind(prior,recall,root)
    out.mkdir(exist_ok=True,parents=True)
    gate = out/'setup.json'
    if mode=='preflight':
        checks = admission(readers,saved,rows,ids)
        write(gate,dict(**evidence,**checks))
        print(checks['observations'])
        return
    setup = files.load(gate)
    assert mode in ('run','verify') and all(setup[k]==v for k,v in evidence.items())
    audit219.admitted(setup,files.load(SPEC))
    replay = mode=='verify'
    original = files.load(out/'scores.json') if replay else None
    results,raw = {},{}
    for seed,models in readers.items():
        s = str(seed)
        results[s],raw[s] = {},{}
        for a in ARMS:
            arm = 'Dense' if a=='Dense' else 'Key'
            prior_run = original['results'][s][a] if replay else None
            item,score = trial(models[arm],a,rows,ids,out/f'{s}-{a}.npz',prior_run)
            results[s][a],raw[s][a] = item,score
            if a in ('Dense','Base'):
                # F202 sums four log probabilities on the GPU. The stored
                # letters are summed on CPU, so allow FP64 reduction roundoff.
                current = drift(score[:128],saved[seed][arm])
                reference = setup['archive'][f'{arm}-{s}']
                for k in ('both','flips'):
                    assert current[k]==reference[k]
                for k in ('mean','maximum'):
                    assert abs(current[k]-reference[k])<=1e-10
            print(s,a,item['medium']['all']['both'],item['medium']['different']['both'],
                  item['far']['all']['both'],round(item['medium']['all']['correct_bits'],3),
                  round(item['timing']['seconds'],2),flush=True)
    result = dict(setup=digest(gate),results=results,summary=decision(raw),work=work(rows))
    if replay:
        assert original==result
    write(out/('verified.json' if replay else 'scores.json'),result)
    print(mode,result['summary'])


if __name__=='__main__':
    torch.use_deterministic_algorithms(True)
    with old.pilot.native.native():
        main(sys.argv[1],*map(Path,sys.argv[2:]))
