"""F103. Independent, read-only CPU checks of archived decisions, losses and samples."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

SOURCE_HASH = '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
SIZES = (32,48,64,96,136)
BITS = 1/math.log(2)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def check(x, y, atol=1e-10):
    np.testing.assert_allclose(x, y, atol=atol, rtol=0, equal_nan=False)


def read(path):
    return json.loads(path.read_text())


def corpus(path):
    data = (Path(__file__).resolve().parents[1]/'00001-karpathy-gpt-local/input.txt').read_bytes()
    require(hashlib.sha256(data).hexdigest() == SOURCE_HASH, 'Original corpus changed')
    n, m = 8*len(data)//10, 9*len(data)//10
    with np.load(path/'data.npz') as fields:
        alpha = fields['alphabet']
        text = fields['text']
        require(alpha.tolist() == sorted(set(data)) and len(alpha)==65, 'alphabet')
        require(alpha[text].tobytes()==data, 'character indices')
        np.testing.assert_array_equal(fields['train'], np.random.default_rng(2931).integers(n-128, size=(10000,25)))
        splits = {k:fields[k] for k in ('train','dev','test','writing')}
    seen = {data[i:i+48] for i in range(n-47)}
    out = {}
    last = n
    for key in ('dev', 'test', 'writing'):
        starts = splits[key]
        width = 256 if key=='writing' else 129
        require(len(starts)==(100 if key=='writing' else 384), key+' count')
        for k in sorted(starts):
            require(last<=k and (k>=m if key!='dev' else k+width<=m), 'overlapping windows')
            last = k+width
            require(last<=len(data), 'window out of bounds')
            require(all(data[i:i+48] not in seen for i in range(k,last-47)), 'train/evaluation collision')
        out[key] = text[starts[:,None]+np.arange(width)]
    c = alpha[out['writing'][:,127]].tobytes()
    require(c.count(b' ')==c.count(b'\n')==50, 'prompt endings')
    out['train'] = text[splits['train'][...,None]+np.arange(33)]
    return out, alpha


def forward(w, inputs):
    """Evaluate weights in double precision, explicitly masking future attention."""
    x = torch.as_tensor(inputs, dtype=torch.long)
    b,t = x.shape
    h = w['embed.weight'].double()[x] + w['pos.weight'].double()[:t]
    d = h.shape[-1]
    mask = torch.ones(t,t,dtype=torch.bool).triu(1)

    def norm(key,z):
        return F.layer_norm(z, (d,), w[key+'.weight'].double(), w[key+'.bias'].double())

    def linear(key,z):
        z = z @ w[key+'.weight'].double().T
        return z + w[key+'.bias'].double() if key+'.bias' in w else z

    for block in ('core.0.', 'core.1.'):
        q,k,v = [z.reshape(b,t,4,d//4).transpose(1,2)
                 for z in linear(block+'qkv',norm(block+'norm1',h)).chunk(3,-1)]
        dots = q @ k.transpose(-2,-1)/math.sqrt(d//4)
        attn = (dots.masked_fill(mask,-torch.inf).softmax(-1) @ v).transpose(1,2)
        h = h + linear(block+'proj',attn.reshape(b,t,d))
        h = h + linear(block+'ff.2',linear(block+'ff.0',norm(block+'norm2',h)).relu())
    return linear('core.3',norm('core.2',h))


def nats(w, rows):
    logp = forward(w, rows[:,:-1]).log_softmax(-1)
    idx = torch.as_tensor(rows[:,1:],dtype=torch.long)
    return -logp.gather(2,idx[...,None]).squeeze(-1).numpy()


def checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def check_state(state, d, steps, lr):
    params = 24*d*d + 280*d + 65
    require(state['d']==d and sum(x.numel() for x in state['model'].values())==params, 'writer width')
    opt = state['opt']
    require(len(opt['state'])==len(state['model']) and opt['param_groups'][0]['lr']==lr, 'optimizer state')
    for i,p in enumerate(state['model'].values()):
        entry = opt['state'][i]
        require(entry['step'].item()==steps,'optimizer clock')
        for a in (p,entry['exp_avg'],entry['exp_avg_sq']):
            require(p.shape==a.shape and torch.isfinite(a).all(),'invalid parameters or moments')


def training(out, rows, name, d, start, clocks, steps, gate=None):
    meta = read(out/(name+'.json'))
    require(meta['steps']==steps and meta['parameter_count']==24*d*d+280*d+65, name+' budget')
    with np.load(out/(name+'-train.npz')) as a:
        cost, win = a['cost'], a['win']
    count = len(clocks)
    require(cost.shape==(steps[-1]-start,25,count),name+' train shape')
    ok = gate(rows['train'][start:steps[-1]]) if gate else np.ones_like(cost,bool)
    np.testing.assert_array_equal(np.isfinite(cost),ok)
    require(np.all(cost>=0) and np.all(ok.any(2)),name+' train losses')
    np.testing.assert_array_equal(win,cost.argmin(2))
    np.testing.assert_array_equal(np.bincount(win.ravel(),minlength=count),meta['counts'])
    for index,s in enumerate(steps):
        updated = np.array([(win[:s-start]==i).any(1).sum() for i in range(count)])
        saved = checkpoint(out/f'{name}-{s}.pt')
        require(len(saved)==count,name+' writers')
        for state, clock in zip(saved,clocks+updated):
            check_state(state,d,clock,.0003 if start else .001)
        for k,key in [('test','bpc'),('dev','dev')]:
            with np.load(out/f'{name}-{s}-{k}.npz') as a:
                e, chosen = a['loss'],a['win']
            require(e.shape==(384,128,count) and np.isfinite(e).all() and e.min()>=0,name+' loss shape')
            prefix = e[:,:32].mean(1,dtype=np.float64)
            if gate:
                prefix[~gate(rows[k][:,:33])] = np.inf
            # GPU reductions can round near ties differently. Bound any discrepancy.
            check(prefix[np.arange(384),chosen],prefix.min(1),atol=2e-6)
            suffix = e[np.arange(384),32:,chosen]
            check(suffix.mean(dtype=np.float64)*BITS, meta[key][index])
            if k=='test' and count>1:
                # Positive means the prefix winner also beat its sibling on
                # the unseen suffix, conditional on being selected globally.
                delta = (e[np.arange(384),32:,chosen^1].astype(float)-suffix)*BITS
                print(name,'own test suffix gain vs sibling',
                      [(int((chosen==j).sum()), round(float(delta[chosen==j].mean()),6) if j in chosen else None)
                       for j in range(count)])
            ids = [0,97,263,383]
            for j,state in enumerate(saved):
                check(nats(state['model'],rows[k][ids]),e[ids,:,j],atol=2e-4)
    np.testing.assert_array_equal(updated,meta['updates'])
    print('Checked',name,'test',round(meta['bpc'][-1],6),'winner updates',updated.tolist())
    return clocks+updated


def selector(out):
    with np.load(out/'calibrate.npz') as a:
        starts, cost, limit = a['starts'],a['costs'],float(a['limit'])
    with np.load(out/'data.npz') as a:
        require(len(starts)==4096 and np.diff(np.sort(starts)).min()>=33, 'overlapping calibration')
        require(np.isin(starts,a['train'][5000:7500]).all(), 'selector used unseen data')
        x = a['text'][starts[:,None]+np.arange(33)]
    gate = checkpoint(out/'gate.pt')
    require(limit==gate['limit'], 'calibration cutoff')
    require(cost.shape==(3072,2) and np.isfinite(cost).all(), 'teacher assignment')
    for j,state in enumerate(checkpoint(out/'split-7500.pt')):
        ref = np.concatenate([nats(state['model'],batch).mean(1) for batch in np.split(x[:3072],24)])
        check(cost[:,j],ref,atol=1e-5)
        data = x[:3072][cost.argmin(1)==j].astype(int)
        pairs = np.full((65,65),.5)
        np.add.at(pairs,(data[:,:-1],data[:,1:]),1)
        pairs /= pairs.sum(-1,keepdims=True)
        triples = np.tile(pairs*8,(65,1,1))
        np.add.at(triples,(data[:,:-2],data[:,1:-1],data[:,2:]),1)
        triples /= triples.sum(-1,keepdims=True)
        check(gate['bi'][:,:,j],-np.log2(pairs),atol=1e-6)
        check(gate['tri'][:,:,:,j],-np.log2(triples),atol=1e-6)

    # Use cost differences directly, in double precision.
    bi = np.diff(gate['bi'].double().numpy(),axis=-1)[...,0]
    tri = np.diff(gate['tri'].double().numpy(),axis=-1)[...,0]

    def gap(rows):
        g = bi[rows[...,0],rows[...,1]]
        for k in range(31):
            g += tri[rows[...,k],rows[...,k+1],rows[...,k+2]]
        return g/32

    check(np.quantile(np.abs(gap(x[3072:])),.25),limit,atol=2e-6)

    def eligible(rows):
        g = gap(rows)
        return np.stack([g>=-limit,g>=-limit,g<=limit,g<=limit],-1)
    return eligible


def check_forks(out, rows):
    """Reconstruct opposing parameter shifts and the first batch before any updates."""
    for stem, start, seed, names in (
            ('base48', 5000, 2932, ['split']),
            ('split', 7500, 2933, ['tree','flat'])):
        rng = torch.Generator().manual_seed(seed)
        scores = []
        for parent in checkpoint(out/f'{stem}-{start}.pt'):
            plus, minus = {}, {}
            for k,x in parent['model'].items():
                z = torch.randn(x.shape,generator=rng)
                delta = .001 * z * (torch.linalg.norm(x)/torch.linalg.norm(z))
                plus[k], minus[k] = x + delta, x - delta
            for params in [plus,minus]:
                scores.append(nats(params,rows['train'][start]).mean(1))
        for name in names:
            with np.load(out/f'{name}-train.npz') as a:
                observed = a['cost'][0]
            eligible = np.isfinite(observed)
            check(np.stack(scores,1)[eligible],observed[eligible],atol=1e-5)


def verify_models(out, rows):
    sizes = read(out/'size.json')
    for d in SIZES:
        require(sizes[str(d)]==read(out/f'base{d}.json'), 'size summary')
        training(out,rows,'base'+str(d),d,0,np.zeros(1),[625,1250,2500,5000])
    for d in (48,136):
        training(out,rows,'solo'+str(d),d,5000,np.array([5000]),[7500,10000])
    clocks = training(out,rows,'split',48,5000,np.full(2,5000),[7500])
    gate = selector(out)
    training(out,rows,'pair',48,7500,clocks,[10000])
    training(out,rows,'flat',48,7500,clocks.repeat(2),[10000])
    training(out,rows,'tree',48,7500,clocks.repeat(2),[10000],gate)
    check_forks(out,rows)
    return gate


def verify_rules(name, eligible, rank, sched, cost, routes, secondary):
    require(np.all(cost>=0),name+' cost sign')
    queried = np.isfinite(cost)
    expected = np.zeros_like(queried)
    expected[:,sched] = eligible[:,sched]
    np.testing.assert_array_equal(queried,expected)
    np.testing.assert_array_equal(routes,rank[...,0])
    if secondary is not None:
        np.testing.assert_array_equal(secondary,rank[...,1])


def audit_arm(out, name, arm, truth, alphabet, gate, uniform, perm):
    system,_,policy = name.partition('.')
    mix = policy=='mix'
    interval = {'mix':1, '1':1, '16':16, 'shuffle':1}.get(policy,0)
    require(interval==arm['interval'], name+' decision interval')
    if not policy:
        d = int(system[4:])
        base = d not in (48,136) or name.startswith('init')
        ckpt = f'base{d}-5000' if base else f'solo{d}-10000'
    else:
        ckpt = system+'-10000'
    states = checkpoint(out/(ckpt+'.pt'))
    if policy.startswith('leaf'):
        states = [states[int(policy[-1])]]
    writers = [s['model'] for s in states]
    shuffle = policy=='shuffle'
    sched = np.zeros(128,bool)
    if len(writers)>1 and not shuffle:
        sched[::interval or 128] = True
    # All sampled characters and all decisions are checked. Selected CPU
    # logits exercise the same 33 and 128 character histories independently.
    for mode in ('generated','real'):
        with np.load(out/f'{name}-{mode}.npz') as a:
            probs, ids, cost, routes = a['probs'], a['ids'], a['cost'], a['routes']
            second = a['secondary'] if mix else None
        require(probs.shape==(100,128,65) and np.all(probs>=0) and
                cost.shape==(100,128,len(writers)),name+' forecast arrays')
        check(probs.sum(2,dtype=np.float64),1,atol=1e-6)
        seq = np.hstack([truth[:,:128],ids])
        if mode=='generated':
            cdf = np.cumsum(probs,2,dtype=np.float64)
            expected = (cdf < uniform[...,None]*cdf[:,:,-1:]).sum(2)
            np.testing.assert_array_equal(ids,expected)
            require([alphabet[r].tobytes().decode() for r in ids]==arm['text'],name+' text')
            np.testing.assert_array_equal(routes,arm['routes'])
            if mix:
                np.testing.assert_array_equal(second,arm['secondary'])
        else:
            np.testing.assert_array_equal(seq,truth)
            p = probs[np.arange(100)[:,None],np.arange(128),ids]
            check(-np.log2(p.astype(float)).mean(),arm['rolling_bpc'])
            require(np.count_nonzero(np.diff(routes))==arm['real_changes'],name+' real changes')
        short = np.lib.stride_tricks.sliding_window_view(seq[:,95:-1],33,axis=1)
        allow = gate(short) if system=='tree' and sched.any() else np.ones_like(cost,bool)
        rank = np.argsort(cost,axis=2,kind='stable')
        if shuffle:
            with np.load(out/f'tree.1-{mode}.npz') as a:
                rank[...,0] = a['routes'][perm]
        elif sched.any():
            rank = rank[:,np.maximum.accumulate(sched*np.arange(128))]
        verify_rules(name,allow,rank,sched,cost,routes,second)
        i = np.array([0,17,21,50,58,73,87,99])
        k = np.array([0,1,15,16,31,64,112,127])
        context = seq[i[:,None],k[:,None]+np.arange(128)]
        temp = .8 if mode=='generated' else 1.
        dist = np.stack([(forward(w,context)[:,-1]/temp).softmax(1).numpy() for w in writers],1)
        ref = dist[np.arange(len(i)), routes[i,k]]
        if mix:
            ref = (ref+dist[np.arange(len(i)),second[i,k]])/2
        check(probs[i,k],ref,atol=5e-5)
        if sched.any():
            indices = sched[k]
            for j,w in enumerate(writers):
                use = indices & allow[i,k,j]
                if use.any():
                    check(nats(w,context[use,-33:]).mean(1),cost[i[use],k[use],j],atol=1e-5)
    print('Checked', name, 'rolling BPC', round(arm['rolling_bpc'],6))


def changes(out):
    """Check the price of each real-text switch against staying with the previous leaf."""
    summary = read(out/'summary.json')
    with np.load(out/'tree.1-real.npz') as a:
        choices, costs, p, y = a['routes'], a['cost'], a['probs'], a['ids']
    prev = np.roll(choices,1,axis=1)
    changed = choices!=prev
    changed[:,0] = False
    q = np.empty_like(p)
    for j in range(4):
        with np.load(out/f'tree.leaf{j}-real.npz') as a:
            leaf = a['probs']
        check(leaf[choices==j],p[choices==j],atol=1e-6)
        q[prev==j] = leaf[prev==j]
    i,t = np.where(changed)
    gain = np.log2(p[i,t,y[i,t]].astype(float)/q[i,t,y[i,t]])
    in_pair = choices[i,t]//2==prev[i,t]//2
    eligible = np.isfinite(costs[i,t,prev[i,t]])
    for key,mask in [('all',changed[i,t]),('old_eligible',eligible),('old_excluded',~eligible),
                     ('between_pairs',~in_pair),('within_pair',in_pair)]:
        item = summary['changes'][key]
        require(item['n']==mask.sum() and item['helped']==(gain[mask]>0).sum(),key+' changes')
        if mask.any():
            check(item['mean'],gain[mask].mean())
    for name,item in summary['fixed']['arms'].items():
        check(item['bpc'],read(out/(name+'.json'))['bpc'][-1])


def surface_checks(out, writing):
    import re
    reference = (Path(__file__).resolve().parents[1]/'00001-karpathy-gpt-local/input.txt').read_text()
    train = reference[:8*len(reference)//10]
    seen = {train[i:i+48] for i in range(len(train)-47)}

    def words(s):
        return re.findall(r'[a-z]+(?=[^a-z])',s.lower())
    vocab = set(words(train))
    scores = read(out/'metrics.json')['arms']
    for name, arm in dict(writing['arms'], real={'text':writing['real']}).items():
        values = scores[name]
        tokens = [w for row in arm['text'] for w in words(row)]
        check(np.mean([w in vocab for w in tokens]),values['known_rate'])
        check(np.mean([any(s[i:i+48] in seen for i in range(81)) for s in arm['text']]),values['copy_rate'])
        check(1-np.mean([len({s[i:i+12] for i in range(117)}) for s in arm['text']])/117,values['repeat_rate'])
        if name=='real':
            continue
        changes = np.diff(arm['routes'])!=0
        require(values['switches']==changes.sum() and
                values['switched_prompts']==changes.any(1).sum(), 'switch counts')
        count = 100*(127//arm['interval']) if arm['interval'] else 0
        require(values['opportunities']==count, 'opportunities')
        check(12800/(100+changes.sum()),values['mean_run'])
        if count:
            check(values['switch_rate'],changes.sum()/count)


def blind_checks(out, writing):
    key = read(out/'key.json')
    ratings = read(out/'ratings.json') if (out/'ratings.json').is_file() else {}
    for sheet, table in key.items():
        packet = (out/'blind'/(sheet+'.txt')).read_bytes()
        require(hashlib.sha256(packet).hexdigest()==table['sha256'], 'blind packet changed')
        answers = []
        if ratings and (sheet.startswith('part') or 'pair.1' in ratings['arms']):
            answers = (out/'blind'/(sheet+'.ratings')).read_text().split()
            require(len(answers)==len(table['trials']), 'packet length')
        lines = packet.decode().splitlines()
        require(len(lines)==len(table['trials']), 'trials')
        for k,(arm,i,j,correct) in enumerate(table['trials']):
            text = writing['real'][i] if arm=='real' else writing['arms'][arm]['text'][i]
            a,b = [writing['prompts'][u][-80:] for u in (i,j)]
            require(a!=b and a[-1]==b[-1], 'blind decoys')
            if correct=='B':
                a,b = b,a
            require(lines[k].replace(r'\n','\n').split('|')==[f'{k+1:03}',a,b,text], 'blind packet mismatch')
            if answers:
                rating = answers[k]
                g,m,r,c = map(int,rating[:4])
                ok = int(rating[4]==correct)
                require(ratings['by_prompt'][arm][i]==[g,m,r*ok,c,ok,r], 'rating mismatch')
    if ratings:
        for arm, scores in ratings['by_prompt'].items():
            check(np.mean(scores,axis=0),[ratings['arms'][arm][key] for key in ratings['columns']])
            if arm!='tree.1':
                x = np.array(ratings['by_prompt']['tree.1'])-scores
                check(x[:,1].mean(),ratings['tree_one_minus'][arm]['meaning'][0])
    print('Checked blind packets and', len(ratings.get('arms',{}))*100, 'judgments')



def match_checks(out,writing):
    """Recover prompts and sides from the two texts without reading the scoring key."""
    rows = {s[-80:]:i for i,s in enumerate(writing['prompts'])}
    arms = {'real':writing['real'], **{k:writing['arms'][k]['text'] for k in ['solo136','tree.1']}}
    correct = dict.fromkeys(arms,0)
    coverage = {arm:set() for arm in arms}
    for reader in range(3):
        path = out/'match'/f'reader{reader}.txt'
        answers = ''.join(path.with_suffix('.ratings').read_text().split())
        items = path.read_text().splitlines()
        seen = set()
        for item,answer in zip(items,answers,strict=True):
            _,left,right,x,y = item.replace(r'\n','\n').split('|')
            i,j = rows[left],rows[right]
            require(left[-1]==right[-1] and i!=j and answer in 'AB','pair')
            seen.update((i,j))
            options = [(arm,'A' if a==i else 'B') for arm,t in arms.items()
                       for a,b in ((i,j),(j,i)) if t[a]==x and t[b]==y]
            require(len(options)==1,'ambiguous pair')
            arm,side = options[0]
            correct[arm] += int(answer==side)
            coverage[arm].add((i,j))
        require(len(items)==50 and len(seen)==100,'prompt reuse')
    require(all(len(v)==50 and v==coverage['real'] for v in coverage.values()),'unbalanced pairs')
    require(correct==read(out/'match.json')['correct'],'matching scores')
    print('Recovered masked matches',correct)


@torch.inference_mode()
def main(out):
    torch.set_num_threads(1)
    rows,alphabet = corpus(out)
    gate = verify_models(out,rows)
    writing = read(out/'writing.json')
    for key, chars in zip(['prompts','real'], np.split(rows['writing'],2,axis=1)):
        require(writing[key]==[alphabet[r].tobytes().decode() for r in chars],key+' mismatch')
    rng = np.random.default_rng(2934)
    u = rng.random((100,128))
    order = rng.permutation(100)
    while np.any(order==np.arange(100)):
        order = rng.permutation(100)
    with np.load(out/'draws.npz') as a:
        np.testing.assert_array_equal(a['uniform'],u)
        np.testing.assert_array_equal(a['shuffle'],order)
    expected = {'init48','init136','tree.shuffle'} | {'solo'+str(d) for d in SIZES}
    expected.update(f'{k}.{p}' for k in ('pair','tree','flat') for p in ('fixed','16','1','mix'))
    expected.update(f'{k}.leaf{j}' for k,n in [('pair',2),('tree',4)] for j in range(n))
    require(set(writing['arms'])==expected,'missing writing arm')
    for name,arm in writing['arms'].items():
        audit_arm(out,name,arm,rows['writing'],alphabet,gate,u,order)
    changes(out)
    surface_checks(out,writing)
    blind_checks(out,writing)
    if (out/'match.json').exists():
        match_checks(out,writing)
    print('F103 CPU audit passed')


if __name__=='__main__':
    main(Path(sys.argv[1]))
