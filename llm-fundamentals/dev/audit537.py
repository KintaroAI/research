"""F537. Check feature timing, solver stationarity, all choices, savings and elapsed times on CPU."""
import hashlib
from pathlib import Path
import sys
import numpy as np
import torch

import recsa_selective_data as source
from audit257 import load, digest
from audit524 import archive, close, feature_rows, predict, replay

NAMES = ['Recent','Always','Before','After','Cascade','Address','Cosine','Fast','AllFast']
FAST = ('Fast','AllFast')
eq = np.testing.assert_array_equal


def design(a, tables):
    """Rebuild overlap using membership of single IDs and pair IDs."""
    w, ok = tables
    q = a['query'].astype('i8')
    x = w[q]*ok[q]
    once = np.zeros_like(x, bool)
    for i, text in enumerate(q):
        once[i, np.unique(text,return_index=True)[1]] = True
    u = once*x
    b = [once.sum(1)/96,ok[q].sum(1)/96,x.mean(1),x.std(1),(x**2).mean(1),
         u.sum(1),(u**2).sum(1),u.max(1),(u>=4).sum(1),(u>=6).sum(1),(x-u).max(1),
         (x-u).sum(1),(x[:,1:]*x[:,:-1]).max(1)]
    for j in (0,32,64):
        sl = slice(j,j+32)
        b.extend((x[:,sl].max(1),x[:,sl].mean(1),u[:,sl].sum(1),(x-u)[:,sl].sum(1)))
    b = np.column_stack(b)
    sides = []
    for j in (0,1):
        words = a['records'][:,j].astype('i8')
        found = np.stack([np.isin(row,r) for row,r in zip(q,words)])
        q2 = q[:,1:]+10000*q[:,:-1]
        w2 = words[:,1:]+10000*words[:,:-1]
        pair = np.stack([np.isin(row,r) for row,r in zip(q2,w2)])*x[:,1:]*x[:,:-1]
        kept = u*found
        raw = x*found
        rep = raw-kept
        side = [a['cosine'][:,j],(kept>0).sum(1),kept.sum(1),kept.max(1),(kept**2).sum(1),
                (kept>=4).sum(1),(kept>=6).sum(1),rep.sum(1),rep.max(1),
                (pair>0).sum(1),pair.max(1),pair.sum(1),kept.sum(1)/np.maximum(1.,u.sum(1))]
        for t in (0,64):
            side.extend((raw[:,t:t+32].max(1),raw[:,t:t+32].sum(1)))
        sides.append(np.column_stack(side))
    return b, np.column_stack((b,np.maximum(*sides), abs(sides[0]-sides[1])))


def mixture(a, params, approximate=None):
    net, mean, scale = params
    if approximate is not None:
        a = dict(a, observed=approximate['approx-obs'], reference=approximate['approx-ref'])
    x = np.clip((feature_rows(a)-mean)/scale,-8.,8.)
    w = predict(net,x)
    take = 1+np.argmax(w[:,1:],1)
    out = np.zeros_like(w)
    out[:,0] = w[:,0]
    out[np.arange(len(x)),take] = 1-w[:,0]
    return out


def head(fit, name, data):
    x = (data-fit[name+'-mean'])/fit[name+'-sd']
    v = fit[name+'-b']
    return v[0]+(x*v[1:]).sum(1)


def check_fit(a, tables, fit, params):
    b,h = design(a,tables)
    close(fit['before'],b)
    close(fit['after'],h)
    w = mixture(a,params)
    close(fit['w'],w)
    eq(fit['read'][:,0],a['suffix'])
    eq(fit['read'][np.arange(len(b)),1+a['rank']],a['winner'])
    gain = (a['suffix']-replay(w,fit['read'])).sum(-1)
    close(gain,fit['gain'])
    hit = a['truth'] > 0
    eq(hit,fit['hit'])
    for name,x in [('Before',b),('After',h),('Address',h)]:
        mu,sd = x.mean(0),x.std(0)
        close(fit[name+'-mean'],mu)
        close(fit[name+'-sd'],np.where(sd < 1.e-10,1.,sd))
        if name == 'Address':
            pos,neg = hit*1.,1.-hit
        else:
            pos,neg = np.clip(gain,0,None),np.clip(-gain,0,None)+.25
        val = head(fit,name,x)
        prob = 1/(1+np.exp(-val))
        grad = (prob*(pos+neg)-pos)/(pos+neg).sum()
        z = (x-mu)/fit[name+'-sd']
        slopes = z.T @ grad + .01*fit[name+'-b'][1:]
        assert abs(grad.sum()) < 1.e-9 and np.max(abs(slopes)) < 1.e-9
        trace = fit[name+'-trace']
        assert trace[-1,1] < 1.e-10 and np.diff(trace[:,0]).max() < 1.e-12
        close(fit[name+'-cuts'],np.quantile(val,[.75,.5,.25]))
    front = head(fit,'Before',b)
    cutoff = np.quantile(front,.15)
    close(cutoff,fit['Cascade-front'])
    keep = front > cutoff
    pass_rate = np.array([.25,.5,.75])*len(keep)/keep.sum()
    close(fit['Cascade-cuts'],np.quantile(head(fit,'After',h)[keep],1-pass_rate))
    close(fit['Cosine-cuts'],np.quantile(a['cosine'].max(1),[.75,.5,.25]))


def predictions(a, tables, choices, prices, fit, params):
    b,h = design(a,tables)
    close(choices['before'],b)
    close(choices['after'],h)
    pre = head(fit,'Before',b)
    after = head(fit,'After',h)
    scores = dict(Before=pre,After=after,Address=head(fit,'Address',h),
                  Cosine=a['cosine'].max(1),Cascade=after)
    full = np.ones(len(pre),bool)
    visit = dict(Recent=~full,Always=full,AllFast=full)
    call = dict(visit)
    for i,suffix in enumerate(('25','','75')):
        for key, z in scores.items():
            k = key+suffix
            ready = z > fit[key+'-cuts'][i]
            visit[k] = (pre > fit['Cascade-front']) if key == 'Cascade' else (ready if key == 'Before' else full)
            call[k] = ready & visit[k]
    call['Fast'],visit['Fast'] = call['After'],full
    for k in call:
        eq(choices['call-'+k],call[k])
        eq(choices['search-'+k],visit[k])
    eq(prices['approx-obs'][:,:,:32],a['observed'][:,:,:32])
    eq(prices['approx-obs'][:,:,64:],a['observed'][:,:,64:])
    eq(prices['approx-ref'][:,32:],a['reference'][:,32:])
    if 'single_observed' in a:
        eq(prices['approx-obs'],a['single_observed'])
        eq(prices['approx-ref'],a['single_reference'])
    close(prices['exact-weight'],a['old'])
    close(prices['exact-cost'],a['prior_cost'])
    for k in ('exact','approx'):
        w = mixture(a,params,prices if k == 'approx' else None)
        close(prices[k+'-weight'],w)
        close(prices[k+'-cost'],replay(w,a['read']))
    return visit, call


def statistics(a, prices, visit, calls, report):
    names = sorted(calls)
    ix = a['ix']
    base = a['suffix']
    gains = {}
    scores = [base-prices[k+'-cost'] for k in ('exact','approx')]
    close(report['recent'],base.mean())
    assert report['opportunities'] == (a['truth']>0).sum()
    x,y = (prices[k+'-weight'] for k in ('exact','approx'))
    change = (x[:,1]>0) != (y[:,1]>0)
    drift = report['drift']
    assert change.sum() == drift['changed']
    assert (change & calls['After']).sum() == drift['changed_selected']
    close(drift['mean'],abs(x[:,0]-y[:,0]).mean())
    close(drift['worst'],abs(x[:,0]-y[:,0]).max())
    table = report['arms']
    for k in names:
        arm = table[k]
        call = calls[k]
        p = y if k in FAST else x
        z = np.where(call[:,None], scores[int(k in FAST)], 0.)
        gains[k] = z.mean(1)[ix]
        assert visit[k].sum() == arm['searched'] and call.sum() == arm['called']
        assert arm['coverage'] == (call & (a['truth']>0)).sum()
        chosen = 1+p[:,1:].argmax(1)
        assert arm['preferred'] == (call & (a['truth']==chosen)).sum()
        positions = 127*len(call)+(255+(413 if k in FAST else 730))*call.sum()
        close(arm['positions'],positions/len(call))
        close(arm['balanced'],z.mean())
        for mode, rows in zip(('present','missing'),ix):
            cost = -z[rows].sum(1)
            r = arm[mode]
            close(r['saved'],z[rows].mean())
            close(r['first'],z[rows,0].mean())
            close(r['worst'],np.clip(cost,0,None).max())
            close(r['positive_cost'],np.clip(cost,0,None).mean())
            assert (cost > 1.e-12).sum() == r['harmed'] and (cost > 1.).sum() == r['over_one']
            assert call[rows].sum() == r['calls']
    u,v = gains['Always'],gains['After']
    effects = dict(cost=-v[1], harm=((u[1] < -1.e-12/32) & (v[1] == 0)).astype('f8'),
                   present75=v[0]-.75*u[0], balanced70=(v-.7*u).mean(0),
                   fast=(gains['AllFast']-u).mean(0), after_vs_fast=(v-gains['Fast']).mean(0))
    rng = np.random.default_rng(5371)
    null = np.zeros((5001,len(names)))
    bucket = np.zeros((5001,len(names)+len(effects)))
    z = np.column_stack([*(gains[k].mean(0) for k in names),*effects.values()])
    rates = [np.column_stack([calls[k][side] for k in names]) for side in ix]
    measured = np.stack([gains['Always'],gains['AllFast']],axis=2)
    is_fast = [int(k in FAST) for k in names]
    for group in sorted(set(a['group'])):
        rows = np.flatnonzero(a['group']==group)
        n = len(rows)
        for j in range(0,5001,125):
            end = min(j+125,5001)
            draws = rng.integers(n,size=(end-j-int(j==0),n))
            mat = np.zeros((end-j,n))
            if not j:
                mat[0] = 1.
            np.add.at(mat, (np.arange(int(j==0),end-j)[:,None],draws),1.)
            bucket[j:end] += mat @ z[rows]
            for side in range(2):
                active = mat @ rates[side][rows].astype('f8')
                average = (mat @ measured[side,rows])/n
                null[j:end] += .5*active*average[:,is_fast]
    bucket /= ix.shape[1]
    null /= ix.shape[1]

    def bounds(v):
        return [v[0],*np.quantile(v[1:],[.025,.975])]

    for i,name in enumerate(names):
        close(table[name]['random'],null[0,i])
        close(table[name]['over_random'],bounds(bucket[:,i]-null[:,i]))
    for i,key in enumerate(effects):
        close(report['effects'][key],bounds(bucket[:,len(names)+i]))


def timed(log, a, report, visit, call, prices):
    rng = np.random.default_rng(5311)
    eq(log['sample'], [rng.choice(1920,512,replace=False) for _ in range(2)])
    times = {k:[] for k in NAMES}
    assert len(log['rounds']) == len(NAMES)
    for j, r in enumerate(log['rounds']):
        assert r['order'] == NAMES[j:]+NAMES[:j]
        for name in NAMES:
            rows = r['data'][name]
            times[name].append(sum(part['seconds'] for part in rows))
            for i, t in enumerate(rows):
                ix = np.asarray(log['sample'][i])+1920*i
                assert t['seconds'] > 0
                n = int(visit[name][ix].sum())
                m = int(call[name][ix].sum())
                assert n == t['queries'] and m == t['calls'] and t['encoded'] == 512*int(n > 0)
                cand,ref = (159,95) if name in FAST else (286,158)
                assert t['logical'] == (2*cand+ref+255)*m+127*512
                assert t['actual'] == 127*512+((2*m+31)//32)*32*cand+((m+31)//32)*32*(ref+255)
                k = 'approx-cost' if name in FAST else 'exact-cost'
                pred = np.where(call[name][ix,None],prices[k][ix],a['suffix'][ix])
                assert t['digest'] == hashlib.sha256(pred.tobytes()).hexdigest()
            for k, v in report[name]['counts'].items():
                assert v == sum(x[k] for x in rows)
    for name,x in times.items():
        close([report[name][k] for k in ('low','median','high')],np.percentile(x,[0,50,100]))
        close(report[name]['ratio'],np.percentile(np.array(x)/times['Always'],50))


def verify(result):
    arms = result['panels']['531']['arms']
    limits = result['panels']['531']['effects']
    a,y = arms['After'], arms['Always']
    passed = a['present']['saved'] >= .85*y['present']['saved'] and a['balanced'] >= .8*y['balanced']
    passed &= a['over_random'][0] > 0
    clear = min(limits['present75'][1],limits['balanced70'][1],a['over_random'][1]) > 0
    quality = 'negative' if not passed else 'success' if clear else 'inconclusive'
    passed = 2*a['missing']['harmed'] <= y['missing']['harmed'] and limits['cost'][0] < .005
    clear = limits['harm'][1] > 0 and limits['cost'][2] < .005
    protect = 'negative' if not passed else 'success' if clear else 'inconclusive'
    speed = 'success' if result['timing']['After']['ratio'] <= .80 else 'negative'
    assert (quality,protect,speed) == tuple(result[k] for k in ('quality','protect','speed'))
    expected = 'success'
    for label in ('inconclusive','negative'):
        if label in (quality,protect,speed):
            expected = label
    assert result['verdict'] == expected


def main(out,root):
    p, codes, docs = source.paths(root)
    cfg = load(out/'setup.json')
    r = load(out/'verified.json')
    assert r == load(out/'scores.json') and digest(out/'setup.json') == r['setup']
    assert codes == cfg['code'] and cfg['docs'] == docs
    assert digest(out/'timings.json') == r['time_sha']
    state = torch.load(p[370]/'Random-4096.pt',map_location='cpu',weights_only=True)
    tables = (state['prior'].numpy().astype('f8'),state['letters'].numpy())
    net = {k:v.numpy() for k,v in torch.load(p[524]/'Utility.pt',
           map_location='cpu',weights_only=True).items()}
    with np.load(p[524]/'training.npz') as file:
        params = (net,file['mean'],file['scale'])
    data, address, wave, _ = source.io.stories(p)
    cases = source.panels(p,data,address,wave)
    fit = archive(out,r,'fit')
    check_fit(cases[455],tables,fit,params)
    cases['full'] = source.joined(source.rolling(p,data,address,wave,True),1920)
    for n in (531,478,'full'):
        rows = cases[n]
        choices = archive(out,r,str(n)+'-choices')
        prices = archive(out,r,str(n)+'-read')
        search, call = predictions(rows,tables,choices,prices,fit,params)
        if n == 'full':
            timed(load(out/'timings.json'),rows,r['timing'],search,call,prices)
        else:
            statistics(rows,prices,search,call,r['panels'][str(n)])
    verify(r)
    print('Verified fitted optima, thresholds, calls, forecasts, random baselines, timing and decisions.')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
