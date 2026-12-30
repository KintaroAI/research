"""F334. Independently count group votes, contextual contrasts and deletion outcomes."""
import hashlib
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load

RULES=('P','C')
SIZES=(1,2,4,8)
ROW=np.arange(768)
CLASS=ROW%8
RNG=np.random.default_rng(3101)
DRAWS=np.column_stack([RNG.choice(np.arange(i,48,2),size=(5000,24)) for i in (0,1)])
TOL=1e-9


def close(x,y,tol=2e-11):
    np.testing.assert_allclose(x,y,atol=tol,rtol=0,equal_nan=False)


def stats(y,q):
    series=y.reshape(48,-1).mean(1)
    close(series,q['episodes'])
    close(y.mean(),q['estimate'])
    close(np.percentile(series[DRAWS].mean(1),[2.5,97.5]),q['ci95'])
    if 'directions' in q:
        close(y.reshape(48,2,8).mean((0,2)),q['directions'])
        close(y.reshape(96,8).mean(0),q['families'])


def unpack(wire):
    table=[]
    for buf in wire.reshape(-1,18):
        number=int.from_bytes(buf,'little')
        ids=[(number>>(9*j))&511 for j in range(16)]
        assert ids==sorted(set(ids))
        table.append(ids)
    return np.asarray(table).reshape(-1,768,16)


def select(support,index):
    count=np.zeros((8,4,512),dtype='i4')
    for k,ids in enumerate(support):
        count[k%8,index[k],ids]+=1
    assert np.all(count.sum(-1)==24*16)
    result={'P':[],'C':[]}
    for g,words in enumerate(count):
        rest=np.delete(count,g,0).reshape(28,512).sum(0)
        total=words.sum(0)
        # Common denominator 1344 for both rules.
        key=dict(P=14*total-2*rest,C=7*(total+4*np.minimum.reduce(words))-2*rest)
        for rule in RULES:
            result[rule].append(sorted(range(512),key=lambda j:-key[rule][j])[:8])
    return {k:np.array(z) for k,z in result.items()}


def binary_mean(bank,candidates):
    means=np.stack([np.bincount(bank[g::8].ravel(),minlength=512) for g in range(8)])
    means=means/np.linalg.norm(means,axis=1)[:,None]
    return np.stack([means[:,batch].sum(2).T/4 for batch in candidates])


def continuous_mean(path,train,panels):
    with np.load(path) as z:
        table=z['table'].astype('f8')
        proj=z['linear'].astype('f8')
        idf=z['idf'].astype('f8')
    def unit(x):
        return x/np.linalg.norm(x,axis=1,keepdims=True)
    def vectors(tokens):
        pooled=np.einsum('nd,ndh->nh',idf[tokens],table[tokens])
        z=pooled@proj.T
        return unit(z-z.mean(1,keepdims=True))
    support=vectors(train)
    centers=unit(np.stack([support[g::8].sum(0) for g in range(8)]))
    return np.stack([vectors(sample)@centers.T for sample in panels])


def vote(scores,labels):
    winners=np.abs(scores-scores.max(1,keepdims=True))<=TOL
    return winners[ROW,labels]/winners.sum(1)


def classify(scores,q,k=1):
    c=q['classification']
    table={}
    for j,key in enumerate(('natural','neutral')):
        v=table[key]=vote(scores[j],CLASS)
        stats(v,c[key])
    for j,key in enumerate(('fresh','familiar')):
        choices=np.stack([vote(scores[2+32*j+i],i//4) for i in range(32)])
        v=table[key]=choices.mean(0)
        stats(v,c[key])
        close(choices.mean(1),c[key]['by_word'])
        close(scores[2+32*j:34+32*j].mean(1).T/k,q['activation'][key])
    detector=np.empty((8,768))
    for g,r in enumerate(q['groups']):
        channels=scores[:,:,g]
        others=[j for j in range(32) if j//4!=g]
        all_rates=channels[2:34].mean(-1)/k
        high=max(others,key=lambda u:all_rates[u])
        assert high==r['strongest']
        natural=channels[0,CLASS==g].mean()/k
        other=channels[0,CLASS!=g].mean()/k
        neutral=channels[1].mean()/k
        baseline=all_rates[others].mean()
        for tag,value in (('natural',natural),('other',other),('neutral',neutral),
                          ('insertion',baseline),('peak',all_rates[high])):
            close(r[tag],value)
        own=all_rates[4*g:4*g+4]
        assert r['strict']==sum(x>all_rates[high]+TOL for x in own)
        assert r['words']==sum(x>neutral+TOL and x>baseline+TOL for x in own)
        assert r['transfer']==(natural>other+TOL and r['words']>=3)
        points=np.zeros(768)
        for a in range(4*g,4*g+4):
            for b in others:
                distance=channels[a+2]-channels[b+2]
                points+=np.where(np.abs(distance)<=TOL,.5,(distance>0).astype('f8'))
        detector[g]=points/112
    assert q['families']==sum(x['transfer'] for x in q['groups'])
    assert q['strict']==sum(x['strict'] for x in q['groups'])
    table['pair']=detector.mean(0)
    stats(table['pair'],c['pair'])
    close(detector.mean(1),c['pair']['families'])
    return table


def search(keys,drop=()):
    out=np.zeros(768)
    omitted=set(drop)
    for i,active in enumerate(keys):
        start=(i//8^1)*8
        eligible=active-omitted
        scores=[len(eligible&other) for other in keys[start:start+8]]
        out[i]=(scores[i%8]==max(scores))/scores.count(max(scores))
    return out


def erase(keys,selected,q):
    np.testing.assert_array_equal(selected,q['selected'])
    frequency=np.bincount(np.array([v for row in keys for v in row]),minlength=512)
    controls=np.empty_like(selected)
    for g,items in enumerate(selected):
        reserved=set(selected.ravel())
        for i in np.lexsort((items,-frequency[items])):
            order=np.argsort(np.abs(frequency-frequency[items[i]]),kind='stable')
            control=next(u for u in order if u not in reserved)
            controls[g,i]=control
            reserved.add(control)
    np.testing.assert_array_equal(controls,q['controls'])
    np.testing.assert_array_equal(frequency[selected],q['counts'])
    np.testing.assert_array_equal(frequency[controls],q['control_counts'])
    close(np.abs(frequency[selected]-frequency[controls]).mean()/768,q['mismatch'])
    intact=search(keys)
    stats(intact,q['intact'])
    specificity={}
    for tag,drop in (('erased',selected),('matched',controls)):
        loss=np.column_stack([intact-search(keys,row) for row in drop])
        own=loss[ROW,CLASS]
        other=loss[CLASS[:,None]!=np.arange(8)].reshape(-1,7).mean(1)
        specificity[tag]=own-other
        stats(own,q[tag]['own'])
        stats(other,q[tag]['other'])
        stats(own-other,q[tag]['specific'])
        close(np.array([loss[g::8].mean(0) for g in range(8)]).T,q[tag]['by_group'])
    stats(specificity['erased']-specificity['matched'],q['excess'])


def verify_rules(scores,trace):
    q=trace['Adjacent']
    for label,a,b in (('combined','C4','P1'),('rule','C4','P4'),('size','P4','P1')):
        for key in ('natural','fresh','pair'):
            stats(q[a][key]-q[b][key],scores['gaps'][label][key])
    for arm in ('Initial','Rotated'):
        stats(q['C4']['natural']-trace[arm]['C4']['natural'],scores['controls'][arm])
    stats(q['C4']['natural']-q['C4']['neutral'],scores['controls']['neutral'])
    focus=scores['views']['Adjacent']['C4']
    gates={k:v['ci95'][0]>0 for k,v in scores['gaps']['combined'].items()}
    gates.update({k:v['ci95'][0]>0 for k,v in scores['controls'].items()})
    gates['breadth']=focus['families']>=4
    assert gates==scores['transfer']
    assert scores['incremental']==all(v['ci95'][0]>0 for v in scores['gaps']['rule'].values())
    action=focus['deletion']
    use={k:action['erased'][k]['ci95'][0]>0 for k in ('own','specific')}
    use['excess']=action['excess']['ci95'][0]>0
    assert use==scores['use'] and scores['balanced']==(action['mismatch']<=.02)
    decision='success'
    if not all(gates.values()):
        decision='negative'
    elif not scores['balanced']:
        decision='inconclusive'
    elif not all(use.values()):
        decision='negative'
    assert scores['decision']==decision


def main(out,root):
    cfg,summary=load(out/'setup.json'),load(out/'verified.json')
    assert digest(out/'setup.json')==summary['setup'] and summary==load(out/'scores.json')
    p={n:root/f'exp_{n:05d}'/('001_'+slug) for n,slug in (
        (257,'corpus'),(313,'filtered'),(326,'lexicon'),(330,'referent'))}
    for k,fp in cfg['code'].items():
        assert digest(Path(__file__).with_name(k+'.py'))==fp
    history={}
    for n,path in p.items():
        assert digest(path/'verified.json')==cfg['f'+str(n)]
        history[n]=load(path/'verified.json')
        assert digest(path/'setup.json')==history[n]['setup']
    assert digest(p[313]/'panel.npz')==history[313]['raw']
    earlier=load(p[330]/'setup.json')
    assert digest(p[330]/'panel.npz')==earlier['panel']
    old,fresh=(dict(np.load(p[n]/'panel.npz')) for n in (313,330))
    train=old['ids'].reshape(768,16)
    assert np.array_equal(train[ROW,old['pos'].ravel()],old['markers'][CLASS,old['word'].ravel()])
    edits=[fresh['ids'].reshape(768,16)]
    assert np.array_equal(edits[0][ROW,fresh['pos'].ravel()],fresh['markers'][CLASS,fresh['word'].ravel()])
    for marker in (fresh['neutral'].item(),*fresh['markers'].flat,*old['markers'].flat):
        batch=edits[0].copy()
        batch[ROW,fresh['pos'].ravel()]=marker
        edits.append(batch)
    assert hashlib.sha256(np.stack(edits).tobytes()).hexdigest()==earlier['edits']
    trace={}
    for arm in ('Initial','Rotated','Adjacent'):
        file=arm+'.npz'
        for n in (326,330):
            assert digest(p[n]/file)==history[n]['raw'][arm]
        weights=p[326]/(arm+'-weights.npz')
        assert digest(weights)==history[326]['raw'][arm+'-weights']
        with np.load(p[326]/file) as z:
            bank=unpack(z['wire16'][0])[0]
        with np.load(p[330]/file) as z:
            fresh_keys=unpack(z['wire'])
        assert fresh_keys.shape==(66,768,16)
        choices=select(bank,old['word'].ravel())
        targets=list(map(set,fresh_keys[0]))
        v=summary['views'][arm]
        trace[arm]={}
        for rule,order in choices.items():
            np.testing.assert_array_equal(order,cfg['selected'][arm][rule])
            for k in SIZES:
                prefix=rule+str(k)
                picks=order[:,:k]
                # Use membership of packet IDs. No access to their preselection strengths.
                channels=np.stack([np.isin(fresh_keys,item).sum(-1) for item in picks],axis=-1)
                trace[arm][prefix]=classify(channels,v[prefix],k)
                erase(targets,picks,v[prefix]['deletion'])
        assert digest(out/file)==summary['raw'][arm]
        with np.load(out/file) as z:
            close(binary_mean(bank,fresh_keys),z['Binary'])
            # Reconstruct in FP64. Preserve the original FP32 model's votes on close decisions.
            close(continuous_mean(weights,train,edits),z['Continuous'],2e-5)
            for key in ('Continuous','Binary'):
                classify(z[key],v[key])
        print('F334 recounted',arm)
    verify_rules(summary,trace)
    print('F334 independent CPU recount passed',summary['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
