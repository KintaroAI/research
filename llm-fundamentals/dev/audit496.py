"""F496. CPU recount of capture, row reconstructions, choices and rankings."""
from pathlib import Path
import sys
import itertools
import numpy as np
import attention_replay as replay
from audit257 import digest,load

METHODS = ('Full','Local','Recent','Mean','Tree','Time8')


def audit_screen(pack,data,name):
    stats = data[name+'_stats']
    answer = data[name+'_reference']
    y = data[name+'_vectorized']
    eq = np.testing.assert_array_equal
    for layer,head in itertools.product(range(4),repeat=2):
        z,ids = replay.load_head(pack,name,layer+1,head+1)
        assert z.shape==(4096,3,64)
        values = z[:,2].astype('f8')
        for j,(t,rows,_) in enumerate(replay.rows(z,np.arange(63,4096,64),METHODS)):
            for m,k in enumerate(METHODS):
                row = rows[k]
                ix = (m,layer,head,j)
                eq(answer[ix],row['output'])
                eq(stats[ix],[row[v] for v in ('error2','norm2','tv','local_reads','exact_reads','summaries','probes')])
                assert abs(row['weights'].sum()-1)<1.e-10
                assert row['weights'].shape==(t+1,)
                np.testing.assert_allclose(row['weights']@values[:t+1],answer[ix],atol=1.e-10)
    err = np.abs(answer-y)
    assert err[0].max()<.0001 and err[1:].max()<.01
    for m in range(6):
        assert np.linalg.norm(err[m])<.001*np.linalg.norm(answer[m])
    return np.sqrt(stats[...,0].sum((1,2,3))/stats[...,1].sum((1,2,3)))


def main(out,f257,f435):
    pack = out/'pack'
    report = load(out/'verified.json')
    setup = load(out/'setup.json')
    assert report==load(out/'scores.json') and digest(out/'setup.json')==report['setup']
    assert setup['f435']==digest(f435/'verified.json') and setup['f257']==digest(f257/'verified.json')
    assert digest(f435/'DenseLong-16384.pt')==setup['checkpoint']
    assert digest(pack/'manifest.json')==report['pack'] and digest(out/'outputs.npz')==report['raw']
    data = dict(np.load(out/'outputs.npz'))
    eq = np.testing.assert_array_equal
    for name,case in load(pack/'manifest.json')['cases'].items():
        for field,entry in case['files'].items():
            f = pack/f'{name}-{field}.npy'
            assert digest(f)==entry['sha256'] and f.stat().st_size==entry['bytes']
        text = np.memmap(f257/(name+'.bin'),mode='r',dtype='<u2')
        eq(text[:4096],np.load(pack/(name+'-text.npy')))
        if name=='report':
            eq(text[1:65537].reshape(16,4096),data['target'])
        rr = audit_screen(pack,data,name)
        np.testing.assert_allclose(rr,[report['replay'][name][k]['error'] for k in METHODS],atol=1.e-12)
        if name=='validation':
            ordering = [METHODS[i] for i in 1+np.argsort(rr[1:],kind='stable')]
            assert ordering==report['ranking']
        print('Checked',name,'projection pack and head comparisons')
    sample = np.random.default_rng(4961).choice(16,(5000,16))
    def bounds(delta):
        return [delta.mean(),*np.quantile(delta[sample].mean(1),[.025,.975])]
    for label,n in [('complete',4096),('tail',1024)]:
        rec = report['forecast'][label]
        losses = {}
        for policy in METHODS:
            t = rec['rows'][policy]
            cost = data[policy+'_bits'][:,-n:]
            choice = data[policy+'_choice'][:,-n:]
            assert cost.shape==choice.shape==(16,n) and np.isfinite(cost).all()
            assert np.min(choice)>=0 and np.max(choice)<10000
            losses[policy] = cost.mean(1)
            error = np.count_nonzero(choice!=data['target'][:,-n:],axis=1)/n
            if policy=='Full':
                e0 = error
            db = bounds(losses[policy]-losses['Full'])
            de = bounds(error-e0)
            eq(t['bits'],cost.mean(1).mean())
            eq(t['error'],error.mean())
            for a,b in [(t['delta'],db),(t['rate'],de)]:
                np.testing.assert_allclose(a,b,atol=1.e-12)
            assert t['change']==(choice!=data['Full_choice'][:,-n:]).sum()
            good = ('negative' if db[0]>=.02 or de[0]>=.005 else
                    'success' if db[2]<.02 and de[2]<.005 else 'inconclusive')
            assert good==t['quality']
        by_price = sorted(METHODS[1:],key=lambda k:losses[k].mean())
        assert rec['order']==by_price
        pairs = list(itertools.combinations(ordering,2))
        wrong = [[a,b] for a,b in pairs if losses[a].mean()>=losses[b].mean()]
        assert wrong==rec['reversed']
        frequencies = sum(losses[a][sample].mean(1)<losses[b][sample].mean(1) for a,b in pairs)
        eq(rec['pairs'],[10-len(wrong),*np.quantile(frequencies,[.025,.975])])
        ok = len(wrong)<=2 and by_price[0]==ordering[0]
        assert rec['decision']==(('success' if rec['pairs'][1]>5 else 'inconclusive') if ok else 'negative')
    assert report['decision']==report['forecast']['complete']['decision']
    print('All forecast costs, rankings, reference arrays and decisions verified.')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
