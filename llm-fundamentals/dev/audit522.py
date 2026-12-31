"""F522. CPU-only validation of lists, coverage, checkpoint selection and hits."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load

eq = np.testing.assert_array_equal


def training(out,score,f257,f441):
    rows = dict(np.load(out/'lists.npz'))
    with np.load(f441/'pairs.npz') as v:
        labels,complete = v['labels'],v['complete']
        assert v['pairs'].max()<135_000_000
    text = np.memmap(f257/'train.bin',dtype='<u2',mode='r')
    a,b = rows['pairs'].T
    total = 69632
    assert len(a)==total and min(a)-24>=135_000_000 and max(b)+1<285_000_000
    assert np.all((b-a>=58)&(b-a<=368)) and np.all(np.diff(b)>0)
    eq(labels[text[a]],labels[text[b]])
    assert (labels[text[a]]!=0).all() and complete[text[a+1]].all() and complete[text[b+1]].all()
    assert max(b[:65536])+1<min(a[65536:])-24
    eq(rows['source'][:total],a)
    start = total
    rng = np.random.default_rng(5221)
    for left,right,n,offset in [(310,328,2048,0),(328,330,128,2048)]:
        split = text[left*10**6:right*10**6]
        yes = (labels[split[:-1]]>0)&complete[split[1:]]
        yes[:24] = False
        yes[-23:] = False
        eligible = np.flatnonzero(yes)+left*10**6
        eq(rows['source'][start:start+len(eligible)],eligible)
        eq(rows['draws'][offset:offset+n],np.stack([
            rng.choice(len(eligible),512,replace=False)+start for _ in range(n)]))
        start += len(eligible)
    assert start==len(rows['source'])
    eq(rows['slot'],rng.integers(8,size=total))
    for row in np.split(rows['order'],2):
        eq(row.ravel(),rng.permutation(65536))
    chosen = rows['selected']
    eq(chosen[np.arange(total),rows['slot']],np.arange(total))
    assert np.all((chosen<total).sum(1)==1)
    assert np.all(np.diff(np.sort(chosen,axis=1),axis=1)>0)
    for batch,draw in enumerate(rows['draws']):
        sl = slice(32*batch,32*(batch+1))
        q = rows['h'][sl]
        sims = q@rows['bank'][draw].T
        picked = chosen[sl]
        cos = np.einsum('ijk,ik->ij',rows['bank'][picked],q)
        diff = abs(cos-rows['cos'][sl])
        assert diff.max()<2.e-6
        hardest = np.sort(sims,axis=1)[:,-7:][:,::-1]
        assert np.isin(picked[picked>=total],draw).all()
        assert abs(hardest-cos[picked>=total].reshape(32,7)).max()<2.e-6
    for start in range(0,total,1024):
        sl = slice(start,start+1024)
        for label,idx,offsets in [('key',rows['source'][chosen[sl]],np.r_[-24:0,1:25]),
                                  ('query',b[sl],np.arange(-32,0))]:
            x = text[idx[...,None]+offsets]
            eq(rows[label][sl],np.where(labels[x],10000,x))
    rec = score['training']
    assert rec['log']==digest(out/'training.npz')
    log = np.load(out/'training.npz')
    eq(log['levels'],rec['validation'])
    assert np.isfinite(log['history']).all() and log['history'].shape==(4096,2)
    assert np.min(log['history'])>0
    rate = log['rates']
    assert len(rate)==4096 and abs(rate[127]-.0001)<1.e-10 and abs(rate[-1]-.00001)<1.e-10
    z = rows['cos'][65536:].astype(float)/.07
    slot = rows['slot'][65536:]
    loss = (np.log(np.exp(z).sum(1))-z[np.arange(4096),slot]).mean()
    assert abs(loss-log['levels'][0,0])<2.e-6
    assert np.mean(z.argmax(1)==slot)==log['levels'][0,1]>.2
    steps = [512,2048,4096]
    assert [digest(out/f'joint-{i}.pt') for i in steps]==rec['weights']
    assert rec['checkpoint']==steps[np.argmin(log['levels'][1:,0])]
    print('F522 training sources, all top-seven choices and validation passed')


def recount(out,score,f520):
    saved = dict(np.load(out/'outputs.npz'))
    swap = np.r_[48:96,0:48,144:192,96:144,288:384,192:288]
    eq(saved['swap'],swap)
    bootstrap = np.random.default_rng(5222).integers(192,size=(5000,192))
    with np.load(f520/'outputs.npz') as old:
        for key in ('positions','cue','oracle'):
            eq(saved[key],old[key])
        for label,v in score['summary'].items():
            arm = 'Hard' if label.startswith('Hard') else 'Base'
            idx = old[arm+'_'+label[len(arm):]]
            eq(idx,saved[label+'_ids'])
            pos = old['positions'][idx]
            hits = (pos>>3)==(saved['cue'][:,None]>>3)
            assert v['available']==hits.any(1).sum()==384-v['missing']
            if label.endswith('Group'):
                z = np.einsum('bij,bj->bi',old[arm+'_keys'][idx].astype(float),old[arm+'_queries'])
            else:
                z = old[arm+'_remote'][idx].astype(float)
            np.testing.assert_allclose(saved[label+'_original'],z/.07,atol=1.e-12,rtol=0.)
            ok = {}
            for name in ('original','joint','displaced'):
                logits = saved[label+'_original'].copy()
                if name!='original':
                    logits += saved[label+'_'+name]
                assert np.isfinite(logits).all()
                pick = np.argsort(-logits,axis=1,kind='stable')[:,0]
                choice = pos[np.arange(384),pick]
                hit = choice//8==saved['cue']//8
                ok[name] = hit
                assert v[name]==dict(hits=hit.sum(),exact=(choice==saved['cue']).sum(),
                    oracle=(hit&saved['oracle']).sum(),lost=(~hit&ok['original']).sum(),
                    recovered=(hit&~ok['original']).sum(),wrong_on_present=v['available']-hit.sum())
            for ref in ('original','displaced'):
                d = ok['joint'].astype(int)-ok[ref]
                paired = np.concatenate([d[:96].reshape(2,48).sum(0),d[96:192].reshape(2,48).sum(0),
                                         d[192:].reshape(2,96).sum(0)])
                eq(v['gains'][ref],[d.sum(),*np.percentile(paired[bootstrap].sum(1),[2.5,97.5])])
    gains = score['summary']['HardGroup']['gains']
    a,b = gains['original'],gains['displaced']
    verdict = 'negative' if a[0]<10 or b[0]<5 else 'inconclusive' if min(a[1],b[1])<=0 else 'success'
    assert score['decision']==verdict
    print('F522 CPU audit passed',verdict)


def main(out,f257,cache,f228,f242,f441,f452,f514,f520):
    score = load(out/'verified.json')
    setup = load(out/'setup.json')
    assert score==load(out/'scores.json') and score['setup']==digest(out/'setup.json')
    assert score['raw']==digest(out/'outputs.npz') and score['lists']==digest(out/'lists.npz')
    for label,path in zip((257,228,242,441,452,514,520),(f257,f228,f242,f441,f452,f514,f520)):
        assert setup[f'f{label}']==digest(path/'verified.json')
    training(out,score,f257,f441)
    recount(out,score,f520)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
