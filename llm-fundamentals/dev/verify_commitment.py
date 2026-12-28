"""F114 CPU audit. No release, sampling, scoring or training program is imported."""
from pathlib import Path
import json
import math
import sys

import numpy as np
import torch

import verify_absence as va
import verify_guarded as vg
import verify_single as vs

NAMES = ('Original','Current','Plain','Guard','Adaptive','Odds','Reverse','Fixed','Clock','Random')
PARTS = {'development':(0,3072,va.GROUPS,va.CUTS),
         'prior':(3072,8192,('S','Sio','G','Gio','H'),range(0,5121,1024)),
         'new':(8192,13312,('S','Sio','G','Gio','H'),range(0,5121,1024))}
F112 = 'a848576c781ea18bd63dc1c2d365a23276214e6cbede81a2e9ddd5a9e1663472'
LOG2 = math.log(2.)


def samples(tree,fixed,mixed,base,prior,out):
    va.manifest(prior,F112,['fresh.npy','fresh.json','SG.npz','SG.json','GS.npz','GS.json',
                            'answers.npz','summary.json'])
    train,dev,hashes = vs.data(base)
    for f,h in va.read(base/'data.json')['base'].items():
        assert vg.digest((mixed/f).read_bytes())==h
    _,earlier,seen = va.history(tree,fixed,mixed)
    np.testing.assert_array_equal(earlier,dev[:2560],strict=True)
    old = np.load(prior/'fresh.npy')
    for blob in (train.tobytes(),dev.tobytes(),old.tobytes(),vg.normalized(va.mt.read('S').decode())):
        seen.update(blob[i:i+48] for i in range(len(blob)-47))
    meta = va.read(out/'fresh.json')
    raw = (tree/'pg100.txt').read_bytes()
    assert vg.digest(raw)==meta['book']=='eb61e33cab23dbe712ad57091ded6c7292ba91ac3bb2764f51a3223ec0068fe5'
    body = vg.normalized(raw[raw.index(b'From fairest creatures'):raw.index(b'*** END OF THE PROJECT')].decode())
    def shard(n,digest):
        blob = va.mt.FILES['data03'][0].with_name('data0'+str(n)+'.json').read_bytes()
        assert vg.digest(blob)==digest
        return json.loads(blob)
    ids = va.read(prior/'fresh.json')['sources']
    prev = shard(6,'b24dcde7800102bebab6186f41cb38e25da7959ca9b0a639670639441e5ab0b8')
    texts = {vg.normalized(prev[p]['story']) for p,_ in ids['G']+ids['H']}
    del prev
    assert meta['shard']=='7ef75088ccb36f4b8d699eb51e306edbb29bf351d4cbcaac81348c41aa3a4d9c'
    current = shard(7,meta['shard'])
    swap = bytes.maketrans(b'io',b'oi')
    rng = np.random.default_rng(2946)
    selected = {k:[] for k in 'SGH'}
    dropped = {k:dict(pair=0,within=0,history_or_selected=0,story=0) for k in 'SGH'}
    starts = {k:[] for k in 'SGH'}
    def audit(k,x,pos,full=None):
        raw = [x] if k=='H' else [x,x.translate(swap)]
        words = [b[i:i+48] for b in raw for i in range(82)]
        if full in texts:
            dropped[k]['story'] += 1
        elif len(set(words[:82]))!=82:
            dropped[k]['within'] += 1
        elif len(set(words))!=len(words):
            dropped[k]['pair'] += 1
        elif any(word in seen for word in words):
            dropped[k]['history_or_selected'] += 1
        else:
            selected[k].append(x)
            starts[k].append(pos)
            seen.update(words)
            if full:
                texts.add(full)
    for idx in rng.permutation(len(body)//129):
        p = int(idx)*129
        audit('S',body[p:p+129],p)
        if len(starts['S'])==1024:
            break
    for idx in rng.permutation(len(current)):
        entry = current[idx]
        k = {'GPT-4':'G','GPT-3.5':'H'}.get(entry['source'])
        if not k or len(starts[k])==1024:
            continue
        text = vg.normalized(entry['story'])
        if len(text)>=129:
            p = int(rng.integers(len(text)-128))
            audit(k,text[p:p+129],[int(idx),p],text)
        if len(texts)==4096:
            break
    rebuilt = []
    for k in 'SGH':
        rebuilt.extend(selected[k])
        if k!='H':
            rebuilt.extend(t.translate(swap) for t in selected[k])
    data = np.load(out/'fresh.npy')
    assert data.shape==(5120,129) and data.dtype==np.uint8
    assert data.tobytes()==b''.join(rebuilt) and vg.digest(data.tobytes())==meta['hash']
    assert meta['prior']==F112 and meta['sources']==starts and meta['rejected']==dropped
    assert meta['seed']==2946 and meta['n']==1024 and meta['groups']==list(PARTS['new'][2])
    print('Rebuilt 5120 new passages, 4096 distinct stories across sets, no 48-character overlap')
    return train,np.vstack((dev,old,data)),hashes


@torch.inference_mode()
def fresh_checks(base,single,order,rows,raw,info,previous):
    sources = ((base,0,'Table'),(base,65536,'Table'),(single,65536,'Most'),(single,65536,'Least'))
    assert info['hashes']==previous['weights'] and info['source']==F112
    assert info['limit']==previous['cutoff'] and info['table']==previous['table']
    assert info['order']==order and info['device']=='cpu' and info['precision']=='float64'
    assert info['data']==vg.digest(rows[8192:].tobytes())
    errors = []
    checks = [8192+i*1024+j for i in range(5) for j in (0,1,17,128,256,511,635,746,1022,1023)]
    bridge = [3072+i*1024+j for i in range(5) for j in (0,1023)]
    tokens = torch.tensor(rows[checks+bridge],dtype=torch.long)
    for root,step,arm in sources:
        for state in va.load(root/order/f'{step:05}'/(arm+'.pt')):
            j = len(errors)
            net = va.te.Model(200,0,2701).eval()
            net.load_state_dict(state['model'])
            assert va.te.model_hash(net)==info['hashes'][j]
            net.double()
            def check(n):
                logits = net(tokens[:,:n])[0]
                return (torch.logsumexp(logits,dim=2)-logits.gather(
                    2,tokens[:,1:n+1,None]).squeeze(-1)).numpy()
            full = check(128)
            np.testing.assert_allclose(raw[checks,:,j],full[:50],rtol=0,atol=1e-10)
            for n in (33,40,56):
                np.testing.assert_allclose(check(n),full[:,:n],rtol=0,atol=1e-10)
            np.testing.assert_allclose(full[50:],raw[bridge,:,j],rtol=2e-5,atol=5e-5)
            errors.append(float(np.max(np.abs(full[50:]-raw[bridge,:,j]))))
    np.testing.assert_allclose(info['errors'],errors,rtol=0,atol=1e-10)
    print(order,'64000 new target forecasts checked, including truncated inputs at 33, 40, 56')


def read_raw(tree,fixed,base,single,prior,out,order,train,rows,hashes):
    earlier,info = (va.read(folder/(order+'.json')) for folder in (prior,out))
    pools = vg.eligible(fixed,base,order,train,rows,earlier)
    archived = vg.forecasts(base,single,order,rows[:8192],pools[:8192],prior,earlier,hashes)
    with np.load(out/(order+'.npz')) as f:
        new,mask = f['nats'],f['eligible']
    assert new.shape==(5120,128,10) and new.dtype==np.float64 and np.isfinite(new).all() and new.min()>=0
    assert vg.digest(new.tobytes())==info['raw'] and vg.digest(mask.tobytes())==info['mask']
    np.testing.assert_array_equal(mask,[[j in p for j in range(4)] for p in pools[8192:]],strict=True)
    raw = np.vstack((archived,new))
    fresh_checks(base,single,order,rows,raw,info,earlier)
    return raw,pools


def outcomes(raw,pools,order,arm):
    """Independent rankings, sequential crossing and truncated path likelihoods."""
    child = 8 if arm=='Most' else 9
    prefix = raw[:,:32].sum(1)
    n = len(pools)
    who = np.empty((10,n),int)
    for i,p in enumerate(pools):
        score = prefix[i].__getitem__
        old = min(p,key=score)
        now = min((j+4 for j in p),key=score)
        who[:4,i] = (old,now,min((old,child),key=score),
                     child if score(old)>score(child)+2*LOG2 else old)
    d = np.zeros((10,n),np.int64)
    suffix = raw[:,32:].transpose(0,2,1)
    ids = np.arange(n)
    actual = np.empty_like(who,float)
    actual[:4] = suffix[ids,who[:4]].sum(-1)
    a,b = suffix[ids,who[0]],suffix[:,child]
    left,right = a.cumsum(1),b.cumsum(1)
    d[4:7] = 96
    for t in range(95):
        cross = np.abs(left[:,t]-right[:,t]) >= math.log(256.)
        d[5,(d[5]==96)&cross] = t+1
    d[6] = d[5]
    d[7] = 24
    pilot = d[5,:3072]
    clock = (int(pilot.sum())+1536)//3072
    d[8] = clock
    rng = np.random.default_rng([2947,['SG','GS'].index(order),['Most','Least'].index(arm)])
    d[9,:3072] = 96
    for start in range(3072,n,3072):
        draw = rng.permutation(3072)
        d[9,start:start+3072] = pilot[draw[:n-start]]
    wrong = np.zeros_like(who,bool)
    for j in range(4,10):
        step = d[j]-1
        ca,cb = left[ids,step],right[ids,step]
        choice = cb>ca if j==6 else cb<ca
        who[j] = np.where(d[j]==96,2,choice)
        # Sum the two expert probabilities up to commitment. Only one path continues.
        head = LOG2-np.logaddexp(-ca,-cb)
        rest_a,rest_b = left[:,-1]-ca,right[:,-1]-cb
        actual[j] = head+np.where(choice,rest_b,rest_a)
        wrong[j] = np.where(choice,rest_b>rest_a,rest_a>rest_b)
    bound = LOG2+np.minimum(left[:,-1],right[:,-1])
    assert (actual[4]<=bound+1e-10).all()
    return dict(clock=clock,d=d,who=who,wrong=wrong,over=actual>bound[None]+96*LOG2*1e-12,
                loss=actual/(96*LOG2))


def bootstrap_counts():
    rng = np.random.default_rng(2948)
    return {n:np.stack([np.bincount(rng.integers(0,n,n),minlength=n)
                        for _ in range(4000)]).astype(float) for n in (256,512,1024)}


def bill(m,pools,d):
    candidates = sum(len(p)+(m>=2) for p in pools)
    cached = candidates*32+96*len(d)+int(sum(d))
    extra = 32 if m<=3 else 64
    positions = np.cumsum(np.arange(32,129))-32
    uncached = 32*candidates+int(sum(positions[d]))+int(positions[96])*len(d)
    return dict(prefixes=candidates,cached=cached,reread=cached+extra*len(d),uncached=uncached)


def details(part,pools,outcomes,draws,stored,case):
    start,end,groups,cuts = PARTS[part]
    nmethods = 8 if part=='development' else 10
    a = {k:x[:nmethods,start:end] for k,x in outcomes.items() if k!='clock'}
    for key in ('d','who'):
        np.testing.assert_array_equal(stored[case+'_'+key],a[key].astype(np.uint8),strict=True)
    np.testing.assert_allclose(stored[case+'_loss'],a['loss'],rtol=0,atol=1e-12)
    out = {}
    for j,loss in enumerate(a['loss']):
        g = {}
        for name,i,h in zip(groups,cuts[:-1],cuts[1:],strict=True):
            s = slice(i,h)
            n = h-i
            dif = loss[s]-a['loss'][4,s]
            row = g[name] = dict(n=n,bpc=float(loss[s].mean()),
                    delta=float((loss[s]-a['loss'][0,s]).mean()),
                    vs_current=float((loss[s]-a['loss'][1,s]).mean()),vs_adaptive=float(dif.mean()))
            if j>3:
                row.update(mean=float(a['d'][j,s].mean()),early=int(sum(a['who'][j,s]!=2)),
                           copy=int(sum(a['who'][j,s]==1)),wrong=int(sum(a['wrong'][j,s])),
                           over=int(sum(a['over'][j,s])))
            if j==5:
                row['ci'] = np.quantile(draws[n]@dif/n,[.025,.975]).tolist()
        old = max(groups[:-1],key=lambda name:g[name]['delta'])
        worst = max(groups,key=lambda name:g[name]['vs_adaptive'])
        checks = dict(retain=all(g[k]['delta']<=.03 for k in groups[:-1]),
                      acquire=g['H']['delta']<=-.03,near_current=g['H']['vs_current']<=.03,
                      near_adaptive=all(r['vs_adaptive']<=.01 for r in g.values()),
                      work=int(sum(a['d'][j]))<=48*(end-start))
        out[NAMES[j]] = dict(groups=g,old=old,worst=worst,checks=checks,passed=all(checks.values()),
                          mean=float(a['d'][j].mean()),cost=bill(j,pools[start:end],a['d'][j]))
    return out


def previous(prior,order,arm,result,cases):
    key = order+'_'+arm
    with np.load(prior/'answers.npz') as z:
        np.testing.assert_array_equal(result['who'][:4,:8192],z[key+'_who'][[0,1,3,4]])
        np.testing.assert_allclose(result['loss'][:5,:8192],z[key+'_loss'][[0,1,3,4,7]],atol=1e-12,rtol=0)
    earlier = va.read(prior/'summary.json')['cases'][order][arm]
    for name,here in [('development','development'),('fresh','prior')]:
        for m in NAMES[:5]:
            old = earlier[name][m]
            value = cases[here][m]
            assert old['cost']['targets']==value['cost']['reread']
            for k,r in old['groups'].items():
                va.equal(r['bpc'],value['groups'][k]['bpc'])


def audit(tree,fixed,mixed,base,single,prior,out):
    torch.set_num_threads(2)
    train,rows,hashes = samples(tree,fixed,mixed,base,prior,out)
    report = va.read(out/'summary.json')
    assert report['rules']==list(NAMES)
    draws = bootstrap_counts()
    verdict = {arm:dict.fromkeys(NAMES,True) for arm in ('Most','Least')}
    timing = True
    with np.load(out/'answers.npz') as stored:
        assert len(stored.files)==36
        for order in ('SG','GS'):
            raw,pools = read_raw(tree,fixed,base,single,prior,out,order,train,rows,hashes)
            for arm in ('Most','Least'):
                result = outcomes(raw,pools,order,arm)
                cases = {p:details(p,pools,result,draws,stored,order+'_'+arm+'_'+p) for p in PARTS}
                previous(prior,order,arm,result,cases)
                va.equal(report['cases'][order][arm],dict(clock=result['clock'],sets=cases),order+arm)
                for part in cases.values():
                    for k,r in part.items():
                        verdict[arm][k] &= r['passed']
                if arm=='Most':
                    new = cases['new']
                    def peak(k):
                        return max(r['vs_adaptive'] for r in new[k]['groups'].values())
                    for k in ('Clock','Random'):
                        timing &= abs(new[k]['mean']-new['Odds']['mean'])<=2 and peak('Odds')<peak(k)
                print(order,arm,'all 3 sets, stopping times, assignments, path losses, costs, intervals and F112 controls')
    va.equal(report['decision'],dict(passed=verdict,primary=verdict['Most']['Odds'],timing=timing))
    print('Verified decisions',report['decision'])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    if sys.argv[1]=='--compare':
        vg.compare(*map(Path,sys.argv[2:]))
    else:
        audit(*map(Path,sys.argv[1:]))
