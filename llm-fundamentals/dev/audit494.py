"""CPU evidence check for F494 using raw per-query positions and probabilities."""
from pathlib import Path
import sys
import numpy as np
from audit257 import load,digest

eq = np.testing.assert_array_equal


def verify_queries(d,paired):
    q = d['q']
    if paired:
        q = np.tile(q[:,None],(1,2))
    for arm in (['Relay','Displaced'] if paired else ['Relay']):
        ids = d[arm+'leaves']
        assert np.all(np.diff(ids)>=0) and (ids==q[...,None]).any(-1).all()
        masked = np.where(ids<q[...,None],d[arm+'weight'],-np.inf)
        allowed = masked==masked.max(-1,keepdims=True)
        earliest = np.where(allowed,ids,q[...,None]).min(-1)
        assert (masked.max(-1)>-np.inf).all()
        eq(earliest,d[arm+'where'])
    source = d['Relaywhere']
    next_ = source+np.where(source%64<32,32,-32)
    eq(d['Nearbywhere'],np.where(next_<=q,next_,source))
    for arm in (['Free','Relay','Nearby','Displaced'] if paired else ['Free','Relay','Nearby']):
        assert (d[arm+'coverage']==q[...,None,None]+1).all()
        eq(d[arm+'work'],d['Freework'])
        if arm!='Free':
            assert (d[arm+'parents']==d[arm+'where'][...,None,None,None]//8).any(-1).all()


def resample(x):
    y = np.random.default_rng(4941).choice(x,(5000,len(x)))
    return [int(x.sum()),*np.quantile(y.sum(axis=1),[.025,.975])]


def main(out,f257,*args):
    setup = load(out/'setup.json')
    r = load(out/'verified.json')
    assert load(out/'scores.json')==r and r['setup']==digest(out/'setup.json')
    assert r['raw']==digest(out/'outputs.npz') and setup['text']==digest(f257/'report.bin')
    for i,f in zip((415,423,420,431,438,461,441,452,489),args,strict=True):
        assert setup[f'f{i}']==digest(f/'verified.json')
    z = dict(np.load(out/'outputs.npz'))
    panel = np.load(args[-2]/'outputs.npz')
    eq(z['chosen'],panel['chosen'])
    assert len(set(z['chosen']))==384
    assert not set(z['chosen']).intersection(np.load(args[3]/'predictions.npz')['chosen'])
    def view(key):
        return {k[len(key)+1:]:v for k,v in z.items() if k.startswith(key+'_')}
    total = 0
    for name in ('Lead','Gap'):
        d = view(name)
        verify_queries(d,True)
        eq(d['cue'],panel['cue']+(3072 if name=='Lead' else 0))
        eq(d['q'],panel['q']+3072)
        eq(d['tgt'],panel['tgt'])
        wins = {}
        for arm in ('Relay','Displaced','Nearby','Free','Sender'):
            score = d[arm+'scores']
            win = (score[:,0,0]>score[:,0,1])&(score[:,1,0]<score[:,1,1])
            wins[arm] = win.astype(int)
            t = r[name][arm]
            assert t['first']==np.count_nonzero(d[arm+'first']==d['tgt']) and t['pairs']==win.sum()
            if arm not in ['Free','Sender']:
                correct = d[arm+'where']//8==d['cue'][:,None]//8
                assert correct.sum()==t['right'] and correct.all(axis=1).sum()==t['both']
        total += wins['Relay']-wins['Sender']
        for arm in ('Free','Displaced','Nearby'):
            eq(resample(wins['Relay']-wins[arm]),r[name]['gains'][arm])
    eq(resample(total),r['combined'])
    text = view('Text')
    verify_queries(text,False)
    corpus = np.memmap(f257/'report.bin',mode='r',dtype='<u2')
    targets = corpus[:120*16385].reshape(120,16385)[:,-32:]
    eq(text['tgt'][...,0],targets)
    eq(text['q'],np.tile(np.arange(4064,4096),(120,1)))
    mask = np.load(args[-3]/'pairs.npz')['labels'][targets]>0
    eq(text['eligible'],mask)
    assert mask.sum()==r['ordinary']['eligible']==setup['eligible'] and mask.sum()>=100
    draw = np.random.default_rng(4941).integers(120,size=(5000,120))
    for arm in ['Relay','Nearby','Free']:
        a = r['ordinary'][arm]
        prob = text[arm+'scores'][...,0]
        err = text['Freescores'][...,0]-prob
        eq(a['bits'],-prob.mean())
        eq(a['correct'],(text[arm+'first']==targets).sum())
        eq(a['changed'],(text[arm+'first']!=text['Freefirst']).sum())
        eq(a['harmed'],np.count_nonzero(err>0))
        eq(a['worst'],err.max())
        for cat,valid in [('names',mask),('overall',np.ones_like(mask))]:
            costs = np.where(valid,err,0.).sum(1)
            samples = costs[draw].sum(1)/valid.sum(1)[draw].sum(1)
            np.testing.assert_allclose(a[cat],[err[valid].mean(),*np.percentile(samples,[2.5,97.5])],
                                       rtol=1.e-9,atol=1.e-12)
    g,r0 = r['Gap'],r['ordinary']['Relay']
    effects = np.array(list(g['gains'].values()))
    ok = (g['Relay']['pairs']>=75 and g['Relay']['both']>=96 and effects[:,0].min()>=30
          and r['Lead']['Relay']['pairs']>=.9*r['Lead']['Free']['pairs'])
    confident = effects[:,1].min()>0
    held = r0['names'][0]<.05 and r0['overall'][0]<.002
    sure = r0['names'][2]<.05 and r0['overall'][2]<.002
    def choice(point,high):
        return ('success' if high else 'inconclusive') if point else 'negative'
    assert r['decision']==dict(joint=choice(ok and held,confident and sure),
        recall=choice(ok,confident),safety=choice(held,sure),sender=choice(total.sum()>0,r['combined'][1]>0))
    print('All interventions, scores, subsets, draws, intervals and outcomes verified.')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
