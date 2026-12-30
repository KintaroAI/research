"""F434. Check all held-out lexical choices and frozen prediction gates on CPU."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

from audit418 import arrays, check_intervals, costs, digest, load, same

eq = np.testing.assert_array_equal


def review_fit(x,y,matrix,kind):
    w,c = matrix[:-1],matrix[-1]
    same(x.mean(0)@w+c,y.mean(0))
    a,b = x-x.mean(0),y-y.mean(0)
    if kind=='Shift':
        same(w,np.eye(256))
    elif kind=='Orthogonal':
        same(w.T@w,np.eye(256))
        # The cross-product at the maximizer must attain the sum of singular values.
        g = a.T@b
        same((g*w).sum(),np.linalg.svd(g,compute_uv=False).sum())
    else:
        same(a.T@(b-a@w),(.01*np.square(a).sum()/256.)*w)


def check_map(m,w,x,y,d,bank,train):
    assert w.nbytes==526336 and w.shape==(257,256) and w.dtype==np.float64
    if m=='Constant':
        same(w[-1],y[train].mean((0,1)))
        eq(w[:-1],np.zeros((256,256)))
    elif m in ('Shape','Refine'):
        eq(w,bank['map'+('0' if m=='Shape' else '4')])
    elif m=='Shift':
        review_fit(x,y,w,'Shift')
    elif m=='Wrong':
        a = d[:2048]
        review_fit(x[a],y[a[np.arange(2048)^1024]],w,'Ridge')
    else:
        kind = m.rstrip('0123456789')
        n = int(m[len(kind):])
        review_fit(x[d[:n]],y[d[:n]],w,kind)


def lexical(payload,q,y,truth):
    # Remove one common positive factor per query. Re-evaluate via CPU Torch.
    candidates = torch.from_numpy(y.T.copy())
    candidates /= torch.linalg.vector_norm(candidates,dim=0)
    scores = []
    for block in torch.from_numpy(q).split(500):
        raw = block@candidates
        winner = raw.argmax(1)
        row = len(scores)*500
        real = torch.from_numpy(truth[row:row+len(block)])
        val = raw[torch.arange(len(real)),real,None]
        ties = (raw==val)&(torch.arange(10000)[None,:]<real[:,None])
        rank = 1+((raw>val)|ties).sum(1)
        scores.append(torch.stack([winner,rank],dim=1))
    best,r = torch.cat(scores).T.numpy()
    eq(best,payload['winner'])
    eq(r,payload['rank'])
    return (r==1).mean(),(r<11).mean()


def verify_summary(rows,summary,excluded):
    data = {k:v[:,:8].sum(1)/8. for k,v in rows.items()}
    effects,events,states = {},{},{}
    for k,item in summary.items():
        x = data[k]
        denom = (data['Swap']-data['Own']).mean()
        same(x.mean(),item['bits'])
        same(x[excluded].mean(),item['excluded'])
        same((data['Swap']-x).mean()/denom,item['recovered'])
        if k in ('Swap','Own','Adapted'):
            continue
        effects[k] = e = item['effects']
        for other in ('Swap','Own','Adapted','Constant','Shift','Wrong'):
            events[k,other] = data[other]-x,np.ones(len(x))
        events[k,'excess'] = .2*(data['Swap']-data['Own'])+data['Own']-x,np.ones(len(x))
        events[k,'excluded'] = np.where(excluded,data['Swap']-x,0),excluded*1.
        if k in ('Constant','Shift','Wrong') or k.endswith('10000'):
            assert 'decision' not in item
            continue
        enough = (min(data[u].mean()-x.mean() for u in ('Constant','Shift','Wrong'))>=.02
                  and (data['Swap']-x)[excluded].mean()>0 and item['one']>=.1
                  and item['recovered']>=.8)
        confident = all(e[u]['ci95'][0]>0 for u in ('excess','excluded','Constant','Shift','Wrong'))
        states[k] = 'negative' if not enough else ('success' if confident else 'inconclusive')
        assert states[k]==item['decision']
    check_intervals(effects,events,8192,4182)
    return states


def main(out,root):
    f = root/'exp_00418/001_bridge'
    g = root/'exp_00428/001_peer'
    setup,s = load(out/'setup.json'),load(out/'verified.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    assert setup['f428']==digest(g/'verified.json') and setup['f418']==digest(f/'verified.json')
    for k,h in s['raw'].items():
        assert h==digest(out/(k+'.npz'))
    arc = arrays(f/'inputs.npz')
    report = arc['report']
    targets = np.c_[report[:,16:24],report[:,32:40]]
    ids = np.random.default_rng(4341).permutation(10000)
    held = ids[2048:]
    cand = np.random.default_rng(4343).permutation(10000)
    truth = np.argsort(cand)[held]
    eq(cand[truth],held)
    forbidden = set(ids[:2048])
    outside = np.array([not forbidden.intersection(row[:15]) for row in report])
    assert len(held)==7952 and len(forbidden)==2048 and len(outside)==8192 and outside.sum()==391
    for k,v in (('ids',ids),('excluded',outside),('report',report)):
        assert sha256(v.tobytes()).hexdigest()==setup[k]
    stream = np.memmap(root/'exp_00257/001_corpus/train.bin',mode='r',dtype='<u2')
    train = np.lib.stride_tricks.sliding_window_view(stream,15)[arc['starts'][:4096]+40]
    tables = {k:torch.load(path/'terminal.pt',map_location='cpu',weights_only=True)
              ['table.weight'][:10000].numpy().astype(float)
              for k,path in [('A',root/'exp_00258/001_dense'),('B',g)]}
    gate = load(g/'qualification.json')
    states = {}
    for k in ('AB','BA'):
        a,b = k
        src = tables[a]*gate['scale'][k][0]
        tgt = tables[b]
        bank = arrays(out/(k+'.npz'))
        for j,rec in enumerate(s['history'][k]):
            u,v = bank['pair'+str(j)].T
            assert len(u)==len(set(u))==len(set(v))==rec['pairs']>=257
            assert (u==v).sum()==rec['correct']
            review_fit(src[u],tgt[v],bank['map'+str(j)],'Orthogonal')
        paths = {'Own':f/'Pool.npz' if b=='A' else g/'BB.npz',
                 'Swap':g/('Swap'+b+'.npz'),'Adapted':g/(k+'.npz')}
        rows = {m:costs(arrays(path),'direct',targets) for m,path in paths.items()}
        summary = s['summary'][k]
        assert len(summary)==19
        for m,item in summary.items():
            if m in ('Own','Adapted'):
                continue
            payload = arrays(out/(k+m+'.npz'))
            words = src[held]
            if m!='Swap':
                rows[m] = costs(payload,'direct',targets)
                w = payload['matrix']
                check_map(m,w,src,tgt,ids,bank,train)
                words = np.c_[words,np.ones(len(held))]@w
            first,ten = lexical(payload,words,tgt[cand],truth)
            same(item['one'],first)
            same(item['ten'],ten)
        print(k,'all lexical ranks, maps and forecasts verified on CPU')
        states[k] = verify_summary(rows,summary,outside)
    assert set(states['AB'])==set(states['BA'])==set(s['decisions'])
    priority = ['negative','inconclusive','success']
    for key,decision in s['decisions'].items():
        assert decision==min((record[key] for record in states.values()),key=priority.index)
    assert s['decision']==s['decisions']['Ridge2048'] and s['matrix']==526336
    print('Story intervals, held-out group and paired decision verified',s['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
