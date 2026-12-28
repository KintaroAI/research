"""F116 CPU audit. Rebuild sample, replay from path probabilities and audit cached emissions."""
from pathlib import Path
import json
import math
import sys

import numpy as np
import torch

import verify_absence as va
import verify_guarded as vg
import verify_single as vs
import verify_commitment as vc

F114 = '73e9214a75ab2c9b64a20cb5b43d620e907ff6da4d047806ddfb4471508a7ec1'
GROUPS = ('S','Sio','G','Gio','H')
RULES = ('Original','Current','Plain','Guard','Adaptive','Odds','Agree','Clock','Hold')
PARTS = {'development':(0,3072),'prior':(3072,8192),'early':(8192,13312),'new':(13312,18432)}
LOG2 = math.log(2.)


def inputs(tree,fixed,mixed,base,prior,early,out):
    for folder,stamp in ((prior,vc.F112),(early,F114)):
        va.manifest(folder,stamp,['fresh.json','fresh.npy','answers.npz','summary.json',
                                  'SG.npz','GS.npz','SG.json','GS.json'])
    train,dev,hashes = vs.data(base)
    for f,h in va.read(base/'data.json')['base'].items():
        assert vg.digest((mixed/f).read_bytes())==h
    _,past,seen = va.history(tree,fixed,mixed)
    np.testing.assert_array_equal(past,dev[:2560],strict=True)
    front = np.vstack((dev,np.load(prior/'fresh.npy'),np.load(early/'fresh.npy')))
    for blob in (train.tobytes(),front[:3072].tobytes(),front[3072:8192].tobytes(),
                 front[8192:].tobytes(),vg.normalized(va.mt.read('S').decode())):
        seen.update(blob[i:i+48] for i in range(len(blob)-47))
    def read(n):
        path = va.mt.FILES['data03'][0].with_name(f'data{n:02}.json')
        return path.read_bytes()
    stories = set()
    for folder,n in ((prior,6),(early,7)):
        source = va.read(folder/'fresh.json')
        raw = read(n)
        assert vg.digest(raw)==source['shard']
        entries = json.loads(raw)
        for k in ('G','H'):
            for i,_ in source['sources'][k]:
                stories.add(vg.normalized(entries[i]['story']))
        del entries
    assert len(stories)==4096
    info = va.read(out/'fresh.json')
    raw = (tree/'pg100.txt').read_bytes()
    assert vg.digest(raw)==info['book']=='eb61e33cab23dbe712ad57091ded6c7292ba91ac3bb2764f51a3223ec0068fe5'
    text = vg.normalized(raw[raw.index(b'From fairest creatures'):raw.index(b'*** END OF THE PROJECT')].decode())
    shard = read(8)
    assert vg.digest(shard)==info['shard']=='229d47021d3fcdf28359a5a9a8f60e400e4c89318705fa42abc02740f9d7ac77'
    entries = json.loads(shard)
    swap = bytes.maketrans(b'io',b'oi')
    rng = np.random.default_rng(2949)
    starts,kept,skips = {},{},{}
    for k in 'SGH':
        starts[k],kept[k] = [],[]
        skips[k] = dict(within=0,pair=0,history_or_selected=0,story=0)
    def account(k,x,offset,source=None):
        words = [x[i:i+48] for i in range(82)]
        pieces = words if k=='H' else words+[w.translate(swap) for w in words]
        if source in stories:
            skips[k]['story'] += 1
        elif len(set(words))!=82:
            skips[k]['within'] += 1
        elif len(set(pieces))!=len(pieces):
            skips[k]['pair'] += 1
        elif any(w in seen for w in pieces):
            skips[k]['history_or_selected'] += 1
        else:
            seen.update(pieces)
            starts[k].append(offset)
            kept[k].append(x)
            if source:
                stories.add(source)
    for pos in rng.permutation(len(text)//129):
        p = int(pos)*129
        account('S',text[p:p+129],p)
        if len(kept['S'])==1024:
            break
    for pos in rng.permutation(len(entries)):
        item = entries[pos]
        k = {'GPT-4':'G','GPT-3.5':'H'}.get(item['source'])
        if k and len(kept[k])<1024:
            x = vg.normalized(item['story'])
            if len(x)>=129:
                p = int(rng.integers(len(x)-128))
                account(k,x[p:p+129],[int(pos),p],x)
        if len(stories)==6144:
            break
    raw = []
    for k in GROUPS:
        raw.extend([x.translate(swap) if len(k)>1 else x for x in kept[k[0]]])
    rows = np.load(out/'fresh.npy')
    assert rows.dtype==np.uint8 and rows.shape==(5120,129)
    assert rows.tobytes()==b''.join(raw) and vg.digest(rows.tobytes())==info['hash']
    assert info['sources']==starts and info['rejected']==skips
    assert info['prior']==vc.F112 and info['early']==F114 and info['seed']==2949
    assert info['n']==1024 and info['groups']==list(GROUPS)
    timing = np.random.default_rng(2952)
    timed = {k:timing.permutation(1024)[:16] for k in 'SGH'}
    ids = np.concatenate([timed[k[0]]+1024*i for i,k in enumerate(GROUPS)])
    np.testing.assert_array_equal(ids,np.concatenate([info['timed'][k] for k in GROUPS]))
    print('Rebuilt 5120 new passages and 80 timed rows. No overlapping 48-character windows.')
    return train,np.vstack((front,rows)),hashes,ids


@torch.inference_mode()
def forecasts(fixed,base,single,prior,early,out,order,train,rows,hashes,ids):
    prev = va.read(prior/(order+'.json'))
    pools = vg.eligible(fixed,base,order,train,rows,prev)
    raw = [vg.forecasts(base,single,order,rows[:8192],pools[:8192],prior,prev,hashes)]
    for folder,start in ((early,8192),(out,13312)):
        info = va.read(folder/(order+'.json'))
        with np.load(folder/(order+'.npz')) as z:
            values,eligible = z['nats'],z['eligible']
        assert values.shape==(5120,128,10) and values.dtype==np.float64
        assert np.isfinite(values).all() and values.min()>=0
        assert info['data']==vg.digest(rows[start:start+5120].tobytes())
        assert info['hashes']==prev['weights'] and info['source']==vc.F112
        assert info['order']==order and info['limit']==prev['cutoff'] and info['table']==prev['table']
        assert info['device']=='cpu' and info['precision']=='float64'
        assert info['raw']==vg.digest(values.tobytes()) and info['mask']==vg.digest(eligible.tobytes())
        np.testing.assert_array_equal(eligible,[[i in pool for i in range(4)]
                                               for pool in pools[start:start+5120]],strict=True)
        raw.append(values)
    S = ((base,0,'Table'),(base,65536,'Table'),(single,65536,'Most'),(single,65536,'Least'))
    check_ids = np.r_[ids, np.arange(0,5120,1024),np.arange(1023,5120,1024)]
    tokens = torch.tensor(rows[13312+check_ids],dtype=torch.long)
    slot = 0
    for source,step,arm in S:
        for state in va.load(source/order/f'{step:05}'/(arm+'.pt')):
            net = va.te.Model(200,0,2701).eval()
            net.load_state_dict(state['model'])
            assert va.te.model_hash(net)==info['hashes'][slot]
            logits = net.double()(tokens[:,:128])[0]
            cost = torch.logsumexp(logits,dim=2)-logits.gather(2,tokens[:,1:,None]).squeeze(-1)
            np.testing.assert_allclose(cost.numpy(),raw[-1][check_ids,:,slot],rtol=0,atol=1e-10)
            slot += 1
    print(order,'checked all prior masks and weights and 115200 sampled new forecasts')
    return np.vstack(raw),pools


def paths(raw,pools,order,arm):
    """Find the first threshold crossings by advancing one observation at a time."""
    child = 8 if arm=='Most' else 9
    n = len(raw)
    prefix = raw[:,:32].sum(1)
    who = np.empty((9,n),int)
    d = np.zeros_like(who)
    loss = np.zeros((9,n))
    for i,p in enumerate(pools):
        cost = prefix[i].__getitem__
        old = min(p,key=cost)
        now = min((j+4 for j in p),key=cost)
        who[:4,i] = old,now,min((old,child),key=cost),child if cost(old)>cost(child)+2*LOG2 else old
    ids = np.arange(n)
    price = raw[:,32:].transpose(0,2,1)
    loss[:4] = price[ids,who[:4]].sum(2)
    a,b = price[ids,who[0]].cumsum(1),price[:,child].cumsum(1)
    d[4:7] = 96
    for t in range(95):
        copy_leads = a[:,t]-b[:,t]>=8*LOG2
        original_leads = b[:,t]-a[:,t]>=8*LOG2
        d[5,(d[5]==96)&(original_leads|copy_leads)] = t+1
        consistent = ((who[2]==child)&copy_leads)|((who[2]!=child)&original_leads)
        d[6,(d[6]==96)&consistent] = t+1
    assert np.all(d[6]>=d[5])
    pilot = d[:, :3072].mean(1)
    clock = int(pilot[6]+.5)
    p = float((pilot[6]-pilot[5])/(96-pilot[5])) if pilot[5]!=96 else 0.
    rng = np.random.default_rng([2950,['SG','GS'].index(order),['Most','Least'].index(arm)])
    d[7],d[8] = clock,96
    d[8,3072:] = np.where(rng.uniform(size=n-3072)>=p,d[5,3072:],96)
    wrong = np.zeros_like(d,bool)
    for k in range(4,9):
        step = d[k]-1
        ca,cb = a[ids,step],b[ids,step]
        who[k] = np.where(d[k]<96,ca>cb,2)
        left,right = a[:,-1]-ca,b[:,-1]-cb
        residual = np.where(ca>cb,right,left)
        wrong[k] = residual>np.minimum(left,right)
        loss[k] = LOG2-np.logaddexp(-ca,-cb)+residual
    hit = d[6]<96
    np.testing.assert_array_equal(who[6,hit],who[2,hit]==child)
    assert np.all(loss[4]<=np.minimum(a[:,-1],b[:,-1])+LOG2+1.e-10)
    return dict(d=d,loss=loss/(96*LOG2),who=who,wrong=wrong),clock,p


def contributions(part,s,diff):
    groups = {w+'_'+k+'_'+z:[] for w in ('first','later')
              for k in ('original','copy') for z in ('lost','kept')}
    groups['no_release'] = []
    for i,delta in zip(range(s.start,s.stop),diff,strict=True):
        if part['d'][6,i]==96:
            key = 'no_release'
        else:
            when = 'first' if part['d'][5,i]==part['d'][6,i] else 'later'
            kind = ('original','copy')[part['who'][6,i]]
            key = when+'_'+kind+('_lost' if part['wrong'][6,i] else '_kept')
        groups[key].append(delta)
    return {k:dict(n=len(v),contribution=math.fsum(v)/len(diff)) for k,v in groups.items()}


def summarize(tag,all_rows,pools,draws,saved,key):
    start,end = PARTS[tag]
    groups = va.GROUPS if tag=='development' else GROUPS
    cuts = va.CUTS if tag=='development' else range(0,5121,1024)
    n = 7 if tag=='development' else 9
    part = {k:x[:n,start:end] for k,x in all_rows.items()}
    for k in ('d','who'):
        np.testing.assert_array_equal(saved[key+k],part[k].astype(np.uint8),strict=True)
    np.testing.assert_allclose(saved[key+'loss'],part['loss'],rtol=0,atol=1e-12)
    rows = {}
    for j,name in enumerate(RULES[:n]):
        d = part['d'][j]
        loss = part['loss'][j]
        detail = {}
        for label,i,h in zip(groups,cuts[:-1],cuts[1:],strict=True):
            s = slice(i,h)
            extra = loss[s]-part['loss'][4,s]
            change = loss[s]-part['loss'][5,s]
            r = detail[label] = dict(n=h-i,mean=float(d[s].mean()),bpc=float(loss[s].mean()),
                        delta=float((loss[s]-part['loss'][0,s]).mean()),
                        vs_current=float((loss[s]-part['loss'][1,s]).mean()),
                        vs_adaptive=float(extra.mean()),vs_odds=float(change.mean()),
                        cost=vc.bill(j,pools[start+i:start+h],d[s]))
            if j>=4:
                r.update(copy=int(sum(part['who'][j,s]==1)),released=int(sum(part['who'][j,s]<2)),
                         wrong=int(sum(part['wrong'][j,s])))
            if j==6:
                r['ci'] = {k:np.quantile(draws[h-i]@x/(h-i),[.025,.975]).tolist()
                           for k,x in [('vs_odds',change),('vs_adaptive',extra)]}
                r['release'] = contributions(part,s,extra)
        peak = max(groups,key=lambda k:detail[k]['vs_adaptive'])
        old = max(groups[:-1],key=lambda k:detail[k]['delta'])
        checks = dict(retain=all(detail[k]['delta']<=.03 for k in groups[:-1]),
                      acquire=detail['H']['delta']<=-.03,near_current=detail['H']['vs_current']<=.03,
                      near_adaptive=all(v['vs_adaptive']<=.01 for v in detail.values()),
                      work=int(sum(d))<=48*(end-start))
        rows[name] = dict(mean=float(d.mean()),groups=detail,old=old,worst=peak,
                         checks=checks,passed=all(checks.values()),cost=vc.bill(j,pools[start:end],d))
    return rows


def anchors(early,order,arm,rows,traces):
    original = va.read(early/'summary.json')['cases'][order][arm]['sets']
    with np.load(early/'answers.npz') as saved:
        for k,old in [('development','development'),('prior','prior'),('early','new')]:
            i,j = PARTS[k]
            for a in ('d','loss','who'):
                archived = saved[order+'_'+arm+'_'+old+'_'+a][:6]
                np.testing.assert_allclose(traces[a][:6,i:j],archived,rtol=0,atol=1e-12)
            for m in RULES[:6]:
                ref = original[old][m]
                here = rows[k][m]
                va.equal(here['cost'],ref['cost'])
                for probe,v in ref['groups'].items():
                    va.equal(here['groups'][probe]['bpc'],v['bpc'])


def timings(ns):
    assert ns.dtype==np.int64 and ns.shape==(4,2,80) and np.all(ns>0)
    def info(matrix):
        x,y = [int(matrix[:,j].sum()) for j in range(2)]
        m = matrix.size//2*1.e6
        return dict(adaptive_ms=x/m,agree_ms=y/m,saving=1-y/x)
    return dict(**info(ns),groups={k:info(ns[:,:,16*i:16*i+16]) for i,k in enumerate(GROUPS)},
                rounds=[info(x[None]) for x in ns],pass_time=bool(10*ns[:,1].sum()<=9*ns[:,0].sum()))


def check_timings(report,ns):
    expected = timings(ns)
    actual = report.copy()
    # Rounds contain records. Compare fields with the same tolerances as the aggregate.
    for row,ref in zip(actual.pop('rounds'),expected.pop('rounds'),strict=True):
        va.equal(row,ref)
    va.equal(actual,expected)


def stream(out,order,raw,pools,result,ids):
    info = va.read(out/'stream.json')
    with np.load(out/'stream.npz') as f:
        np.testing.assert_array_equal(f['ids'],ids,strict=True)
        check_timings(info[order],f[order+'_ns'])
        who,d = result['who'],result['d']
        traces = f[order+'_traces']
        selected = f[order+'_choices']
        assert traces.shape==(2,80,96) and selected.shape==(2,80,5)
        for i,j in enumerate(13312+ids):
            old = int(who[0,j])
            costs = raw[j,32:][:,[old,8]]
            partial = costs.cumsum(0)
            prefix = np.r_[0.,LOG2-np.logaddexp(-partial[:,0],-partial[:,1])]
            for z,k in enumerate((4,6)):
                n = int(d[k,j])
                actor = int(who[k,j])
                expected = np.diff(prefix)
                if n<96:
                    expected[n:] = costs[n:,actor]
                np.testing.assert_allclose(traces[z,i],expected,atol=1e-9,rtol=0)
                np.testing.assert_array_equal(selected[z,i],[old,int(who[2,j]==8),n,actor,len(pools[j])])
    print(order,'15360 streamed target losses and all timed choices verified',info[order]['saving'])


def audit(tree,fixed,mixed,base,single,prior,early,out):
    torch.set_num_threads(2)
    train,rows,hashes,ids = inputs(tree,fixed,mixed,base,prior,early,out)
    report = va.read(out/'summary.json')
    assert report['rules']==list(RULES)
    rng = np.random.default_rng(2951)
    draws = {n:np.stack([np.bincount(rng.integers(0,n,n),minlength=n)
                        for _ in range(4000)]).astype(float) for n in (256,512,1024)}
    verdict = {arm:dict.fromkeys(RULES,True) for arm in ('Most','Least')}
    timing = True
    with np.load(out/'answers.npz') as saved:
        assert len(saved.files)==48
        for order in ('SG','GS'):
            raw,pools = forecasts(fixed,base,single,prior,early,out,order,train,rows,hashes,ids)
            for arm in ('Most','Least'):
                result,clock,p = paths(raw,pools,order,arm)
                cases = {k:summarize(k,result,pools,draws,saved,f'{order}_{arm}_{k}_') for k in PARTS}
                anchors(early,order,arm,cases,result)
                va.equal(report['cases'][order][arm],dict(clock=clock,p=p,sets=cases),order+arm)
                for case in cases.values():
                    for k,r in case.items():
                        verdict[arm][k] &= r['passed']
                if arm=='Most':
                    stream(out,order,raw,pools,result,ids)
                    new = cases['new']
                    def peak(k):
                        return max(r['vs_adaptive'] for r in new[k]['groups'].values())
                    for k in ('Clock','Hold'):
                        timing &= abs(new[k]['mean']-new['Agree']['mean'])<=2 and peak('Agree')<peak(k)
                print(order,arm,'4 sets, prefix and suffix winners, times, scores, release errors, costs and CIs')
    va.equal(report['decision'],dict(passed=verdict,primary=verdict['Most']['Agree'],timing=timing))
    print('Verified all decisions',report['decision'])


def compare(one,two):
    for f in ('fresh.npy','fresh.json','SG.npz','SG.json','GS.npz','GS.json','summary.json','answers.npz'):
        assert (one/f).read_bytes()==(two/f).read_bytes(),f
        print('Identical',f,vg.digest((one/f).read_bytes()))
    with np.load(one/'stream.npz') as a,np.load(two/'stream.npz') as b:
        assert a.files==b.files
        for k in a.files:
            if not k.endswith('_ns'):
                np.testing.assert_array_equal(a[k],b[k],strict=True)
    pages = []
    passed = True
    for folder in (one,two):
        lines = (folder/'comparison.html').read_text().splitlines()
        data, = [s for s in lines if s.startswith('const elapsed=')]
        observed = va.read(folder/'stream.json')
        assert json.loads(data.split('=',1)[1])==observed
        pages.append([s for s in lines if s!=data])
        passed &= all(observed[k]['pass_time'] for k in ('SG','GS'))
    assert pages[0]==pages[1]
    print('Identical streaming predictions and decisions, identical viewer except timings')
    print('Both orders and runs saved at least 10% elapsed time:',passed)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    if sys.argv[1]=='--compare':
        compare(*map(Path,sys.argv[2:]))
    else:
        audit(*map(Path,sys.argv[1:]))
