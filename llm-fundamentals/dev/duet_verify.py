"""F104. Read-only CPU checks of the assignment, parent message and masked writing."""
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
import re
import sys

import numpy as np
import torch
from torch.nn import functional as F

from verse_verify import check, checkpoint, corpus, read, require

PAIRS = ('compete', 'random', 'compete_self', 'random_self', 'compete_parent', 'random_parent')
ARMS = ('solo', 'calibrated') + PAIRS
FIELDS = ['grammar', 'meaning', 'relevance', 'continuity']


def blind(out, writing):
    """Rebuild the table by prompt, using the actual packet texts and recorded grades."""
    key = read(out/'key.json')
    ids = {t:i for i,t in enumerate(writing['prompts'])}
    require(len(ids)==100 and set(key)=={f'r{i}' for i in range(9)}, 'packet identifiers')
    texts = {n:v['text'] for n,v in writing['arms'].items()}
    texts['real'] = writing['real']
    seen = set()
    ratings = read(out/'ratings.json') if (out/'ratings.json').exists() else None
    by_prompt = {n:np.full((100,4),-1) for n in texts}
    for reader,meta in key.items():
        packet = out/'blind'/f'{reader}.txt'
        require(hashlib.sha256(packet.read_bytes()).hexdigest()==meta['sha256'], 'packet changed')
        items = packet.read_text().splitlines()
        answers = packet.with_suffix('.ratings').read_text().split() if ratings else [None]*100
        prompts, counts = set(), Counter()
        for k,((name,idx),line,answer) in enumerate(zip(meta['trials'],items,answers,strict=True),1):
            rank,prompt,passage = line.replace(r'\n','\n').split('|')
            require(int(rank)==k and ids[prompt]==idx and 0<=idx<100, 'wrong prompt')
            require(passage==texts[name][idx] and (idx,name) not in seen, 'wrong or duplicate sample')
            prompts.add(idx)
            counts[name]+=1
            seen.add((idx,name))
            if ratings:
                require(re.fullmatch('[01]{4}',answer), 'invalid reading')
                by_prompt[name][idx] = list(map(int,answer))
        require(len(prompts)==len(items)==100 and len(counts)==9 and
                sorted(counts.values())==[11]*8+[12], 'reader coverage')
    require(len(seen)==900,'incomplete assignment')
    if ratings:
        require(ratings['columns']==FIELDS and set(ratings['arms'])==set(texts),'rating schema')
        draws = np.random.default_rng(2946).integers(100,size=(4000,100))
        for name,x in by_prompt.items():
            np.testing.assert_array_equal(x,ratings['by_prompt'][name])
            require(ratings['arms'][name]['n']==100,'reading denominator')
            check(x.mean(0),[ratings['arms'][name][k] for k in FIELDS])
            for other,results in ratings['contrasts'].get(name,{}).items():
                delta = x-by_prompt[other]
                bounds = np.percentile(delta[draws].mean(1),[2.5,97.5],axis=0)
                check(np.vstack([delta.mean(0),bounds]).T,[results[k] for k in FIELDS])
    print('Checked one sample per prompt per reader,',len(seen) if ratings else 0,'ratings')


def surface(out, writing):
    """Count whole alphabetic tokens independently. Locate longest copies by 8-letter seed."""
    text = (Path(__file__).resolve().parents[1]/'00001-karpathy-gpt-local/input.txt').read_text()
    train = text[:len(text)*8//10]
    index = defaultdict(list)
    for i in range(len(train)-7):
        index[train[i:i+8]].append(i)

    def longest(sample):
        best = 0
        for i in range(len(sample)-7):
            if i+best>=len(sample):
                break
            for j in index.get(sample[i:i+8],()):
                n = 8
                while j+n<len(train) and i+n<len(sample) and train[j+n]==sample[i+n]:
                    n += 1
                best = max(best,n)
        if best<8:
            for n in range(7,0,-1):
                if any(sample[j:j+n] in train for j in range(len(sample)-n+1)):
                    return n
        return best

    def tokens(s):
        return re.findall(r'[a-z]+(?=[^a-z])',s.lower())

    vocab = set(tokens(train))
    results = read(out/'metrics.json')['arms']
    for name,entry in dict(writing['arms'],real={'text':writing['real']}).items():
        samples = entry['text']
        require(len(samples)==100 and all(len(s)==128 for s in samples),'passage length')
        metrics = results[name]
        count = Counter(w for s in samples for w in tokens(s))
        total,known = sum(count.values()),sum(v for k,v in count.items() if k in vocab)
        check([total,known,known/total],[metrics[k] for k in ('words','known','known_rate')])
        lengths = [longest(s) for s in samples]
        copies = sum(n>=48 for n in lengths)
        check([max(lengths),copies,copies/100],[metrics[k] for k in ('longest_copy','copy_count','copy_rate')])
        check(lengths,metrics['copy_lengths'])
        unique = sum(len({s[i:i+12] for i in range(117)}) for s in samples)
        check([11700,11700-unique,1-unique/11700],[metrics[k] for k in ('grams','repeats','repeat_rate')])
    print('Checked vocabulary, copies, and repetitions for all nine writing conditions')


def representation(w,inputs,link=None,message=None):
    """CPU float64 attention with an explicit causal mask. Return the normalized state."""
    x = torch.as_tensor(inputs,dtype=torch.long)
    n,t = x.shape
    h = w['embed.weight'].double()[x]+w['pos.weight'].double()[:t]
    mask = torch.ones(t,t,dtype=torch.bool).triu(1)

    def norm(key,z):
        return F.layer_norm(z,(48,),w[key+'.weight'].double(),w[key+'.bias'].double())

    def linear(key,z):
        b = w.get(key+'.bias')
        return F.linear(z,w[key+'.weight'].double(),None if b is None else b.double())

    for block in ('core.0.', 'core.1.'):
        if block=='core.1.' and link is not None:
            info = F.layer_norm(h,(48,)) if message is None else message
            h = h + F.linear(info,link['weight'].double())
        q,k,v = [a.reshape(n,t,4,12).transpose(1,2)
                 for a in linear(block+'qkv',norm(block+'norm1',h)).chunk(3,-1)]
        scores = q @ k.transpose(-2,-1)/math.sqrt(12)
        att = scores.masked_fill(mask,-torch.inf).softmax(-1) @ v
        h = h + linear(block+'proj',att.transpose(1,2).reshape(n,t,48))
        h = h + linear(block+'ff.2',linear(block+'ff.0',norm(block+'norm2',h)).relu())
    return norm('core.2',h)


def forward(children,parent,x,muted=False,other=None):
    message = representation(parent,x if other is None else other) if parent is not None else None
    predictions = []
    for state in children:
        w = state['model']
        h = representation(w,x,None if muted else state.get('link'),message)
        predictions.append(F.linear(h,w['core.3.weight'].double(),w['core.3.bias'].double()))
    return torch.stack(predictions,dim=0)


def shifted(parent):
    rng = torch.Generator().manual_seed(2932)
    out = [dict(model={}) for _ in range(2)]
    for k,x in parent.items():
        noise = torch.randn(x.shape,generator=rng)
        delta = noise * (.001*x.norm()/noise.norm())
        for j,sign in enumerate((1,-1)):
            out[j]['model'][k] = x + sign*delta
    return out


def clocks(state,steps,linked):
    model,opt,link = state['model'],state['opt'],state['link']
    require(sum(v.numel() for v in model.values())==68801,'size')
    require(len(opt['param_groups'])==1+int(linked) and (link is not None)==linked,'optimizer groups')
    model_params = list(model.values())
    params = list(model_params)
    if linked:
        require(list(link)==['weight'] and tuple(link['weight'].shape)==(48,48) and
                float(link['weight'].norm())>0,'link')
        params.append(link['weight'])
    require(len(opt['state'])==len(params),'unaccounted optimizer state')
    for group in opt['param_groups']:
        require(group['lr']==.0003 and group['betas']==(.9,.999) and group['weight_decay']==.01,
                'AdamW parameters')
    for i,x in enumerate(params):
        item = opt['state'][i]
        expected = steps if i==len(model_params) else 5000+steps
        require(item['step'].item()==expected,'mismatched update count')
        for z in (x,item['exp_avg'],item['exp_avg_sq']):
            require(z.shape==x.shape and torch.isfinite(z).all(),'invalid weights or moments')
        require((item['exp_avg_sq']>=0).all(),'negative second moment')


def assignments(src,out):
    expected = []
    for stem in ('split','pair'):
        with np.load(src/f'{stem}-train.npz') as a:
            cost = a['cost']
            require(cost.shape==(2500,25,2) and np.isfinite(cost).all(),'recorded F103 costs')
            np.testing.assert_array_equal(a['win'],cost.argmin(2))
            expected.append(a['win'])
    with np.load(out/'schedule.npz') as a:
        original,shuffled = a['compete'],a['random']
    np.testing.assert_array_equal(original,np.vstack(expected))
    np.testing.assert_array_equal(np.sort(original,axis=1),np.sort(shuffled,axis=1))
    rng = np.random.default_rng(2943)
    np.testing.assert_array_equal(shuffled,np.stack([rng.permutation(x) for x in original]))
    print('Checked every assignment,',np.sum(original!=shuffled),'of',original.size,'rows changed writer')
    return dict(compete=original,random=shuffled)


def training(src,out,parent):
    schedules = assignments(src,out)
    with np.load(src/'data.npz') as a:
        starts = a['train'][[5000,7500]]
        first = a['text'][starts[...,None]+np.arange(129)]
    for name in PAIRS:
        schedule,_,mode = name.partition('_')
        before = shifted(parent)
        for i,end in enumerate((7500,10000)):
            meta = read(out/f'{name}-{end}.json')
            require(meta['name']==name and meta['phase']==i+1,'configuration mismatch')
            require(meta['parent_frozen']==(mode=='parent'),'parent freeze check missing')
            both = schedules[schedule][:end-5000]
            win = both[-2500:]
            np.testing.assert_array_equal(meta['counts'],np.bincount(win.ravel(),minlength=2))
            np.testing.assert_array_equal(meta['updates'],[(win==j).any(1).sum() for j in (0,1)])
            trace = np.load(out/f'{name}-{end}-nats.npy')
            require(trace.shape==(2500,) and np.isfinite(trace).all() and trace.min()>=0,'training log')
            x = first[i]
            logits = forward(before,parent if mode=='parent' else None,x[:,:-1])
            chosen = logits[win[0],np.arange(25)]
            expected = F.cross_entropy(chosen.reshape(-1,65),torch.tensor(x[:,1:].flatten(),dtype=torch.long))
            check(trace[0],float(expected),atol=2e-5)
            saved = checkpoint(out/f'{name}-{end}.pt')
            require(len(saved)==2,'writer count')
            for j,state in enumerate(saved):
                clocks(state,int((both==j).any(1).sum()),bool(mode))
            if name=='compete':
                reference = checkpoint(src/('split-7500.pt' if i==0 else 'pair-10000.pt'))
                diff = max(float((x['model'][k]-y['model'][k]).abs().max()) for x,y in zip(saved,reference)
                           for k in x['model'])
                print('F103 matched assignment replay',end,'max weight difference',diff)
            before = saved
        print('Checked',name,'clocks, training losses and starting predictions')


def score(z,y,temperature=1.):
    """Average probabilities, then measure the log loss in bits per target."""
    require(z.shape==(*y.shape,z.shape[-2],65) and np.isfinite(z).all(),'logit shape')
    a = torch.from_numpy(z).double()
    target = torch.as_tensor(y,dtype=torch.long)[...,None,None].expand(*a.shape[:-1],1)
    normalizer = ((a-a.gather(-1,target))/temperature).exp().sum(-1)
    return -normalizer.reciprocal().mean(-1).log2().numpy()


def check_calibration(z,y,t):
    grid = np.arange(140,261)/200
    require(t in grid,'temperature outside grid')
    a = torch.from_numpy(z).reshape(-1,65)
    target = torch.as_tensor(y,dtype=torch.long).flatten().repeat_interleave(z.shape[-2])
    values = []
    for temp in grid:
        p = (a/float(temp)).softmax(1).gather(1,target[:,None])
        values.append(-p.reshape(-1,z.shape[-2]).mean(1).double().log2().mean().item())
    require(values[list(grid).index(t)]-min(values)<1.e-7,'suboptimal development temperature')


# Include the first and last rows to check the mismatched message wraparound.
I = np.array([0,1,12,20,32,53,76,99])
T = np.array([0,1,15,32,63,96,117,127])


def rolling_contexts(truth,idx=I):
    return truth[idx[:,None],T[:,None]+np.arange(128)]


def eval_scores(children,parent,rows,path,info,final):
    n = len(children)
    with np.load(path) as a:
        for split in ('dev','test'):
            y,z = a[split+'_ids'],a[split+'_logits']
            np.testing.assert_array_equal(y,rows[split][:,33:])
            require(z.shape==(384,96,n,65),'window shape')
            if split=='dev':
                check_calibration(z,y,info['temperature'])
            check(score(z,y).mean(),info[split],atol=1e-6)
            check(score(z,y,info['temperature']).mean(),info[split+'_calibrated'],atol=1e-6)
            ids = [0,71,129,275,383]
            cpu = forward(children,parent,rows[split][ids,:128])
            check(cpu[:,:,32:].permute(1,2,0,3).numpy(),z[ids],atol=2e-4)
        if not final:
            return
        truth = rows['writing']
        y = a['rolling_ids']
        np.testing.assert_array_equal(y,truth[:,128:])
        curves = {}
        for variant in ('rolling','muted','wrong'):
            if variant!='rolling' and parent is None:
                require(info[variant] is None,'invalid intervention')
                continue
            z = a[variant+'_logits']
            require(z.shape==(100,128,n,65),'rolling shape')
            alternate = rolling_contexts(truth,(I-1)%100) if variant=='wrong' else None
            pred = forward(children,parent,rolling_contexts(truth),variant=='muted',alternate)
            check(pred[:,:,-1].transpose(0,1).numpy(),z[I,T],atol=2.e-4)
            if variant=='rolling':
                curves.update(raw=score(z,y),calibrated=score(z,y,info['temperature']))
                if n==2:
                    left,right = score(z[:,:,:1],y),score(z[:,:,1:],y)
                    curves.update(left=left,right=right)
                    check(np.mean(left<right),info['left_better'],atol=1/12800)
                    check((left.mean()+right.mean())/2-curves['raw'].mean(),info['diversity'],atol=1e-6)
                    check(min(left.mean(),right.mean())-curves['raw'].mean(),info['best_individual_gain'],atol=1e-6)
            else:
                curves[variant] = score(z,y)
        for metric,loss in curves.items():
            check(loss.mean(),info[metric],atol=1e-6)
        return {metric:values.mean(1) for metric,values in curves.items()}


def sampling(out,label,children,parent,uniform,rows,alpha,writing,temp):
    with np.load(out/f'{label}-sample.npz') as a:
        p,y = a['probs'],a['ids']
    require(p.shape==(100,128,65) and np.all(p>=0),'sample probabilities')
    check(p.sum(-1,dtype=float),1.,atol=1e-6)
    cdf = p.cumsum(axis=-1,dtype=float)
    np.testing.assert_array_equal(y,(cdf<uniform[:,:,None]*cdf[:,:,-1:]).sum(-1))
    sample = writing['arms'][label]
    require(sample['sample_temperature']==temp,'sampling temperature')
    require([alpha[r].tobytes().decode('ascii') for r in y]==sample['text'],'recorded continuation')
    x = rolling_contexts(np.hstack((rows['writing'][:,:128],y)))
    ref = (forward(children,parent,x)[:,:,-1]/temp).softmax(-1).mean(0).numpy()
    check(ref,p[I,T],atol=4e-5)


def contrasts(curves,stored):
    require(curves.keys()==stored.keys(),'missing comparisons')
    draws = np.random.default_rng(2944).integers(100,size=(4000,100))
    sampled = {k:x[draws].mean(1) for k,x in curves.items()}
    for k,x in curves.items():
        require(set(stored[k])==set(curves)-{k},'missing contrast')
        for j,observed in stored[k].items():
            limits = np.percentile(sampled[k]-sampled[j],[2.5,97.5])
            check([x.mean()-curves[j].mean(),*limits],observed,atol=2e-6)


def decomposition(src,out,curves):
    report = read(out/'audit.json')
    for suffix in ('', '_self', '_parent'):
        row = report['compared_to_random'][suffix or 'plain']
        def difference(key):
            return (curves['compete'+suffix+'.'+key]-curves['random'+suffix+'.'+key]).mean()
        individual = (difference('left')+difference('right'))/2
        check(row['competitive_individual_cost'],individual,atol=1.e-6)
        check(row['competitive_net_gain'],-difference('raw'),atol=1.e-6)
        check(row['extra_mixing_benefit'],individual-difference('raw'),atol=1.e-6)
    replay = report['replay']['rolling']
    with np.load(src/'pair.mix-real.npz') as old:
        p = np.take_along_axis(old['probs'],old['ids'][...,None],2).squeeze(-1).astype(float)
    with np.load(out/'compete-10000-scores.npz') as current:
        bpc = score(current['rolling_logits'],current['rolling_ids'])
    check(replay['original_bpc'],-np.log2(p).mean())
    check(replay['new_bpc'],bpc.mean(),atol=1.e-6)
    check(replay['mean_abs_target_prob_change'],np.abs(np.exp2(-bpc)-p).mean(),atol=1.e-6)



def history_check(out,rows,parent):
    report = read(out/'history.json')
    x = rolling_contexts(rows['writing'])
    other = rolling_contexts(rows['writing'],(I-1)%100)
    target = rows['writing'][I,128+T]
    for arm in ['compete_parent','random_parent']:
        children = checkpoint(out/f'{arm}-10000.pt')
        with np.load(out/f'{arm}-history.npz') as history:
            for num in [0,1,4,8,16,32,64,96,128]:
                ctx = np.where(np.arange(128)<128-num,other,x)
                z = forward(children,parent,x,other=ctx)[:,:,-1].transpose(0,1).numpy()
                raw = history[str(num)]
                check(score(z,target),raw[I,T],atol=5e-5)
                item = report[arm][str(num)]
                check(raw.mean(),item['bpc'])
                check((raw-history['128']).mean(),item['extra'])
            with np.load(out/f'{arm}-10000-scores.npz') as a:
                for k,mode in [('0','wrong'),('128','rolling')]:
                    check(history[k],score(a[mode+'_logits'],a['rolling_ids']),atol=1e-5)
    print('Checked parent history interventions')


def audit(src,out,rows,alpha,parent):
    scores = read(out/'summary.json')
    writing = read(out/'writing.json')
    require(set(writing['arms'])==set(scores['arms'])==set(ARMS),'missing arm')
    require([alpha[x[:128]].tobytes().decode() for x in rows['writing']]==writing['prompts'],'prompt')
    require([alpha[x[128:]].tobytes().decode() for x in rows['writing']]==writing['real'],'real')
    uniform = np.random.default_rng(2934).random((100,128))
    with np.load(src/'draws.npz') as a:
        np.testing.assert_array_equal(a['uniform'],uniform)
    curves = {}
    for name in ('solo',*PAIRS):
        p = parent if name.endswith('_parent') else None
        record = scores['arms'][name]
        for end in (7500,10000):
            final = end==10000
            children = checkpoint(src/f'solo48-{end}.pt' if name=='solo' else out/f'{name}-{end}.pt')
            computed = eval_scores(children,p,rows,out/f'{name}-{end}-scores.npz',
                                   record if final else record['early'],final)
            if final:
                curves.update({f'{name}.{k}':x for k,x in computed.items()})
        sampling(out,name,children,p,uniform,rows,alpha,writing,.8)
        if name=='solo':
            check(scores['arms']['calibrated']['raw'],record['calibrated'])
            sampling(out,'calibrated',children,None,uniform,rows,alpha,writing,.8*record['temperature'])
        print('Checked',name,'rolling BPC',round(record['raw'],6),'temperature',record['temperature'])
    contrasts(curves,scores['contrasts'])
    decomposition(src,out,curves)
    surface(out,writing)
    blind(out,writing)
    if (out/'history.json').exists():
        history_check(out,rows,parent)


@torch.inference_mode()
def main(src,out):
    torch.set_num_threads(2)
    raw = (src/'SHA256SUMS').read_bytes()
    require(hashlib.sha256(raw).hexdigest()=='10d88a851fc55d496ad05d08009e8b5bf1085f6522725d039829aa68f345968f',
            'F103 archive manifest changed')
    files = {name[2:]:digest for digest,name in (line.split() for line in raw.decode().splitlines())}
    for fname in ('base48-5000.pt','data.npz','draws.npz','split-train.npz','pair-train.npz',
                  'solo48-7500.pt','solo48-10000.pt','split-7500.pt','pair-10000.pt','pair.mix-real.npz'):
        require(hashlib.sha256((src/fname).read_bytes()).hexdigest()==files[fname],fname+' changed')
    rows,alpha = corpus(src)
    parent = checkpoint(src/'base48-5000.pt')[0]['model']
    training(src,out,parent)
    audit(src,out,rows,alpha,parent)
    print('F104 CPU checks passed')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
