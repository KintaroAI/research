"""F373. Recount paths and holding intervals from each frozen model on CPU."""
from pathlib import Path
import sys
import numpy as np
from audit257 import load,digest
from audit327 import interval,gallery,win
from audit359 import verify_interval,solve


def main(out,root):
    cfg,r=load(out/'setup.json'),load(out/'scores.json')
    assert r==load(out/'verified.json') and r['setup']==digest(out/'setup.json')
    for k,sha in cfg['code'].items():assert digest(Path(__file__).with_name(k+'.py'))==sha
    for k,sha in r['raw'].items():assert digest(out/(k+'.npz'))==sha
    low=root/'exp_00359/001_ordering'
    high=root/'exp_00371/001_longpieces'
    for n,q in [(359,low),(371,high)]:assert digest(q/'verified.json')==cfg['f'+str(n)]
    panels=dict(f313=dict(np.load(root/'exp_00313/001_filtered/panel.npz')),
                f328=dict(np.load(root/'exp_00328/001_fresh/panel.npz')))
    ids=np.fromfile(root/'exp_00257/001_corpus/report.bin',dtype='<u2')[np.arange(2048)[:,None]*768+np.arange(64)]
    hits={}
    for k,z in r['results'].items():
        if k!='Start':
            alpha=dict(Child=0.,Parent=1.,Both=.5)[k]
            t=r['training'][k]
            assert digest(out/(k+'.pt'))==t['weights']
            assert digest(out/(k+'-log.npy'))==t['log']
            h=np.load(out/(k+'-log.npy'))
            assert h.shape==(t['steps'],16) and np.isfinite(h).all()
            close=lambda a,b:np.testing.assert_allclose(a,b,atol=1e-5,rtol=1e-6)
            close(h[:,0],h[:,2]+(1-alpha)*h[:,3]+alpha*h[:,4])
            close(h[:,2],h[:,11:15].mean(1)+.5*h[:,15])
            for j,m in [(3,5),(4,8)]:close(h[:,j],.1*h[:,m]+h[:,m+1]+h[:,m+2])
        a=np.load(out/(k+'-Memory.npz'))
        np.testing.assert_array_equal(a['ids'],ids)
        v=z['read']
        for tag in ('old','new','donor'):
            same=a[tag]==ids
            interval(same,v[tag]['token'],'text')
            interval(same.all(1),v[tag]['exact'],'text')
        same=a['split']==ids
        assert dict(token=same.mean(),exact=same.all(1).mean())==v['split']
        x,y=(a[j].astype(float).reshape(256,8,4,512) for j in ('pred','other'))
        interval(win(np.einsum('ngpd,nhpd->npgh',x,y[:,:,[1,0,3,2]])),v['forecast'],'text')
        for j,d in panels.items():
            current=dict(key=a['key' if j=='f313' else 'key328'],keyvalid=a['keyvalid'],
                         open16=a['open16' if j=='f313' else 'open328'])
            gallery(current,'key',v[j],d['ids'],d['pos'])
        hits[k]={}
        for name,s in z['panels'].items():
            short=name.startswith('Short')
            a=np.load(out/(k+'-'+name+'.npz'))
            base=(low if short else high)/((name[5:] if short else name[4:])+'.npz')
            src=np.load(base)
            np.testing.assert_array_equal(src['perm'],a['perm'])
            if not short:
                np.testing.assert_array_equal(src['ids'],a['ids'])
                ok=a['read']==src['ids']
                valid=ok.all((1,2))
                assert s['recovery']==dict(token=ok.mean(),pieces=ok.all(2).mean(),intact=valid.sum())
            for j,t in ({'links':s} if short else s['methods']).items():
                rates,w=solve(a[j],a['perm'])
                assert t['count']==w.sum()
                if not short:assert t['intact']==w[valid].sum()
                for metric,b in rates.items():assert abs(t['rates'][metric]-b)<1e-12
                if short or j=='Direct':hits[k][name]=w
        print('Verified',k,flush=True)
    for k,rule in r['checks'].items():
        for j,stats in rule['contrasts'].items():
            for s,t in stats.items():verify_interval(hits[k][s].astype(float)-hits[j][s],t)
        long,short=[hits[k][p+'Contiguous'].mean() for p in ('Long','Short')]
        u=rule['contrasts']['Child']
        diff,change=u['LongContiguous'],u['ShortContiguous']
        ok=long>=.40 and short>=.45 and diff['mean']>=.15 and change['mean']>=-.1
        z=r['results'][k]
        ok=ok and z['read']['new']['exact']['estimate']>=.85
        ok=ok and z['panels']['LongContiguous']['recovery']['pieces']>=.95
        precise=diff['ci95'][0]>0 and change['ci95'][0]>-.1
        assert rule['decision']==('negative' if not ok else 'success' if precise else 'inconclusive')
    assert r['stopped']==any(t['steps']<12288 for t in r['training'].values())
    assert r['decision']==('negative' if r['stopped'] else r['checks']['Both']['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
