"""F542. CPU reconstruction of stream order, unlabelled gates and paired prices."""
from collections import Counter,defaultdict
import math
from pathlib import Path
import sys

import numpy as np
import tokenizers
import torch

import audit311
import audit472
import audit537
from audit257 import digest,load
from audit524 import archive,close,replay
from freshnames_panel import documents
from recall_panel import BLANK
from story_corpus import BASE,canonical
from recsa_calibration_data import bind,arrays

eq = np.testing.assert_array_equal
NAMES = ('After','Address','Cosine')


def inputs(root,out,paths,cfg):
    d = arrays(out/'sources.npz')
    rows = load(out/'rows.json')
    seen = set(documents(rows))
    n = len(d['active'])
    assert n == cfg['screen']['n'] and len(seen) == 49152+n//2+256
    for k in (370,376,386,478):
        assert seen.isdisjoint(documents(load(paths[k]/'rows.json')))
    corpus = root/'exp_00257/001_corpus'
    tok = tokenizers.Tokenizer.from_file(str(corpus/'tokenizer.json'))
    pieces = [bytes.fromhex(z) for z in load(corpus/'pieces.json')]
    schedule = []
    for shard in ('data33.json','data34.json'):
        assert digest(BASE/shard) == cfg['screen']['shards'][shard]
        text = [item['story'].strip() for item in load(BASE/shard)]
        for k,width in [('active',352),('pilot',352),('fill',128)]:
            block = [(info['index'],j) for j,info in enumerate(rows[k]) if info['shard'] == shard]
            assert len(block)*2 == len(d[k])
            if k == 'active':
                schedule.extend(j for _,j in sorted(block))
            for start in range(0,len(block),512):
                group = block[start:start+512]
                batch = tok.encode_batch_fast([text[i] for i,_ in group],add_special_tokens=False)
                for (i,j),tokens in zip(group,batch,strict=True):
                    info = rows[k][j]
                    assert canonical(text[i]).hex() == info['doc']
                    cut = info['offset']
                    assert len(tokens.ids) >= 194 and 0 < cut < len(tokens.ids)-width
                    eq(d[k][j],tokens.ids[cut:cut+width])
                    assert not BLANK.search(b''.join(pieces[z] for z in d[k][j]))
    order = np.array(schedule)
    eq(np.sort(order),np.arange(n))
    questions = np.r_[d['active'],d['pilot']]
    x = np.r_[questions[:,:128],d['fill']]
    train = np.memmap(corpus/'train.bin',mode='r',dtype='<u2')
    for seq in (np.r_[x[:,:64],x[:,64:]],questions[:,224:320],questions[:,224:],questions[:,320:]):
        assert not audit311.overlap(train,seq).any()
    for b in range(2):
        ids = np.r_[np.arange(n).reshape(2,2,-1)[:,b].ravel(),np.arange(n,n//2+49152)]
        eq(d['bank'][b],np.random.default_rng([4783,b]).permutation(ids))
    print('Verified exact story origins, arrival order and training exclusions.',flush=True)
    return d,order


def recover(x,q,letters,routes,v):
    # Independently reconstruct capped postings and the lexical shortlist.
    words = [audit472.events(row,letters) for row in x]
    count = Counter()
    posts = defaultdict(list)
    for i,w in enumerate(words):
        count.update(w)
        for token in w:
            if count[token] <= 16:
                posts[token].append(i)
    price = {k:math.log2((len(x)+1)/(m+1)) for k,m in count.items()}
    for i,row in enumerate(q):
        w = audit472.events(row,letters)
        top = sorted((count[k],k) for k in w if k in count)[:16]
        visit = [j for _,token in top for j in posts[token]]
        ids = set(visit)
        before = len(ids)
        for j in range(16):
            if len(ids) >= 16:
                break
            ids.add(j)
        common = {j:words[j]&w for j in ids}
        candidates = sorted(ids,key=lambda j:(-math.fsum(price[t] for t in common[j]),j))
        eq(candidates[:16],routes['pool'][i])
        eq(routes['work'][i],[len(w),len(top),len(visit),before,len(ids)-before,
                              sum(len(words[j]) for j in ids),sum(map(len,common.values()))])
    key = routes['key']
    for name in ('Even','RareKeys'):
        ids = routes['visited'] if name == 'Even' else routes['pool'][:,1:]
        assert ids.min() >= 0 and ids.max() < len(key)
        for s in range(0,len(q),32):
            section = slice(s,s+32)
            part = np.sort(ids[section],axis=1)
            assert np.all(np.diff(part,axis=1) > 0)
            scores = (key[part]*v[section,None]).sum(-1)
            rank = np.argsort(-scores,axis=1,kind='stable')
            best = np.take_along_axis(part,rank[:,:2],axis=1)
            if name == 'RareKeys':
                best = np.c_[routes['pool'][section,0],best[:,0]]
            eq(best,routes[name][section])


def scores(fit,tables,q,selected,key,v):
    k = key.astype('f8')
    cos = (k*v[:,None]).sum(2)/np.sqrt((k*k).sum(2)*(v*v).sum(1)[:,None])
    a = dict(query=q,records=selected,cosine=cos)
    _,features = audit537.design(a,tables)
    out = np.column_stack([audit537.head(fit,name,features) for name in NAMES[:2]]+[cos.max(1)])
    return cos,out


def anchors(path,fit,tables,cfg):
    source = arrays(path/'sources.npz')
    rows = {}
    r = load(path/'verified.json')
    for b in (0,1):
        trace = archive(path,r,f'b{b}-keys')
        vector = trace['v'].astype('f8')
        x = np.r_[source['active'][:,:128],source['fill']][source['bank'][b]]
        q = source['active'][source['ask'][b],224:320]
        for name in ('Even','RareKeys'):
            selected = archive(path,r,f'b{b}-'+name)['final']
            _,values = scores(fit,tables,q,x[selected],trace['key'][selected],vector)
            rows[b,name] = values
    for name,limits in cfg['anchor'].items():
        close(limits,np.quantile(np.r_[rows[0,name],rows[1,name]],.5,axis=0))


def order_check(a,fixed,anchor):
    values = a['scores']
    eq(a['Fixed'],values>fixed)
    eq(a['Anchor'],values>anchor)
    partial = []
    for stream in values.reshape(-1,128,3):
        for j in range(128):
            if j < 8:
                cutoff = fixed
            else:
                ordered = np.sort(stream[max(j-64,0):j],axis=0)
                h = len(ordered)
                cutoff = (ordered[(h-1)//2]+ordered[h//2])/2
            partial.append(cutoff)
    eq(a['past'],partial)
    eq(a['Past'],values>partial)
    return {policy+name:a[policy][:,j] for j,name in enumerate(NAMES)
            for policy in ('Fixed','Anchor','Past')}


def controls(out,r,packet,order,tables,params,fit,cfg):
    baseline = None
    paths = {}
    fixed = np.array([fit[k+'-cuts'][1] for k in NAMES])
    eq(fixed,cfg['fixed'])
    for b in (0,1):
        bank = packet['bank'][b]
        x = np.r_[packet['active'][:,:128],packet['fill']][bank]
        q = packet['active'][order,224:320]
        tag = f'b{b}-'
        trace = archive(out,r,tag+'routes')
        v = trace['v'].astype('f8')
        if b:
            eq(v,previous)
        previous = v
        recover(x,q,tables[1],trace,v)
        for name in ('Even','RareKeys'):
            a = archive(out,r,tag+name)
            ids = trace[name]
            eq(a['ids'],ids)
            cos,z = scores(fit,tables,q,x[ids],trace['key'][ids],v)
            close(a['cosine'],cos)
            close(a['scores'],z)
            calls = order_check(a,fixed,cfg['anchor'][name])
            calls.update(Recent=np.zeros(len(q),bool),Always=np.ones(len(q),bool))
            y = archive(out,r,tag+name+'-read')
            w = audit537.mixture(dict(y,cosine=cos),params)
            close(w,y['w'])
            eq(y['read'][:,1],y['read'][:,2])
            if baseline is None:
                baseline = y['read'][:,0]
            eq(y['read'][:,0],baseline)
            close(baseline.mean(),r['baseline'])
            close(replay(w,y['read']),y['cost'])
            gain = (baseline-y['cost']).mean(1)
            choice = ids[np.arange(len(ids)),np.argmax(w[:,1:],1)]
            paths[b,name] = calls,gain,np.isin(order,bank),(bank[choice]==order)
    return paths


def scoring(paths,r):
    n = len(paths[0,'Even'][1])
    m = n//128
    rng = np.random.default_rng(5421)
    counts = np.empty((5000,m))
    for start in (0,m//2):
        ix = rng.integers(m//2,size=(5000,m//2))
        counts[:,start:start+m//2] = np.stack([(ix == j).sum(1) for j in range(m//2)],1)
    def bounds(seq):
        return [seq.mean(),*np.quantile(counts@seq/m,[.025,.975])]
    series = {}
    for name in ('Even','RareKeys'):
        a,b = (paths[i,name] for i in range(2))
        eq(a[2],~b[2])
        for span,left,right in [('overall',0,128),('early',0,32),('late',96,128),('cold',0,8)]:
            idx = np.arange(n).reshape(m,128)[:,left:right]
            gain,has,chosen = [np.c_[a[j][idx],b[j][idx]] for j in (1,2,3)]
            for key,report in r['results'][name][span].items():
                call = np.c_[a[0][key][idx],b[0][key][idx]]
                cost = np.where(call,gain,0)
                assert report['calls'] == call.sum() and report['trials'] == call.size
                assert report['chosen'] == (call&chosen).sum()
                assert report['positions'] == (1112*call+127*~call).sum()
                assert report['missing_calls'] == (call&~has).sum()
                loss = -32*np.minimum(cost*~has,0)
                assert report['harmed'] == (loss>0).sum()
                close([report['lost'],report['worst']],[loss.sum(),loss.max()])
                baseline = 0.
                for arm in (a,b):
                    for present in (True,False):
                        eligible = arm[2][idx] == present
                        mass = np.sum(arm[0][key][idx]&eligible,axis=1)
                        average = np.sum(arm[1][idx]*eligible,axis=1)/eligible.sum(1).clip(min=1)
                        baseline += mass*average/(2*(right-left))
                close(report['random'],baseline.mean())
                table = dict(balanced=cost.mean(1),rate=call.mean(1),
                             harm=(loss>0).sum(1)/(right-left),over_random=cost.mean(1)-baseline,
                             present=cost[has].reshape(m,-1).mean(1),
                             missing=cost[~has].reshape(m,-1).mean(1))
                for k,v in table.items():
                    close(report[k],bounds(v))
                if span == 'overall':
                    series[name,key] = table
    p,y = (series['RareKeys',key] for key in ('PastAfter','Always'))
    fixed = series['RareKeys','FixedAfter']['rate']
    terms = dict(present75=p['present']-.75*y['present'],balanced70=p['balanced']-.70*y['balanced'],
                 prevented=y['harm']-p['harm'],recovery=fixed-p['rate'],fixed=fixed,
                 shift=fixed-series['Even','FixedAfter']['rate'])
    for tag,key in [('address','PastAddress'),('cosine','PastCosine'),('anchor','AnchorAfter')]:
        terms['vs_'+tag] = p['balanced']-series['RareKeys',key]['balanced']
    for k,v in terms.items():
        close(r['effects'][k],bounds(v))


def verdict(r):
    sample = r['results']['RareKeys']
    e = r['effects']
    a,y = [sample['overall'][k] for k in ('PastAfter','Always')]
    rates = [sample[z]['PastAfter']['rate'][0] for z in ('overall','late')]
    budget = min(rates) >= .45 and max(rates) <= .55
    positive = y['present'][0] > 0 and y['balanced'][0] > 0
    retention = positive and a['present'][0] >= .85*y['present'][0] and a['balanced'][0] >= .8*y['balanced'][0]
    quality = retention and a['over_random'][0] > 0
    proof = min(a['over_random'][1],e['present75'][1],e['balanced70'][1]) > 0
    protect = y['harmed'] and 2*a['harmed'] <= y['harmed'] and a['missing'][0] > -.005
    safe = e['prevented'][1] > 0 and a['missing'][1] > -.005
    for name,point,bound in [('budget',budget,True),('quality',quality,proof),('protect',protect,safe),
                             ('decision',budget and quality and protect,proof and safe),
                             ('shift',e['shift'][0] >= .2,e['shift'][1] > 0)]:
        assert r[name] == ('negative' if not point else 'inconclusive' if not bound else 'success')


def main(out,root):
    paths,source = bind(root)
    cfg,r = load(out/'setup.json'),load(out/'verified.json')
    assert all(cfg[k] == v for k,v in source.items())
    assert r == load(out/'scores.json') and digest(out/'setup.json') == r['setup']
    assert digest(out/'sources.npz') == cfg['sources'] and digest(out/'rows.json') == cfg['origins']
    assert all(row['value'] == 0 for row in cfg['observations'])
    assert cfg['pilot']['supplied'] >= .02 and cfg['pilot']['supplied'] > cfg['pilot']['shuffled']
    packet,order = inputs(root,out,paths,cfg)
    state = torch.load(paths[370]/'Random-4096.pt',map_location='cpu',weights_only=True)
    tables = state['prior'].numpy().astype('f8'),state['letters'].numpy()
    fit = arrays(paths[537]/'fit.npz')
    net = {k:v.numpy() for k,v in torch.load(paths[524]/'Utility.pt',map_location='cpu',
                                             weights_only=True).items()}
    training = arrays(paths[524]/'training.npz')
    params = (net,training['mean'],training['scale'])
    anchors(paths[478],fit,tables,cfg)
    paths = controls(out,r,packet,order,tables,params,fit,cfg)
    scoring(paths,r)
    verdict(r)
    print('Verified historical medians, independent ordered decisions, answers, intervals and workload.')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
