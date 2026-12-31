"""F559. Independent CPU geometry and costs, including sample vocabulary replay."""
from pathlib import Path
import sys
import numpy as np
from audit257 import load,digest
from audit552 import costs,close,interval,EQ,TOL
import recsa_contcheck as source
import recsa_contstory as src

METHODS = ('Eight','Full','Mean','Stride')


def check_geometry(layout,group,panel,lex,at):
    counted = {'span':0,'wide':0,'fallback':0,'compact':at.size*8}
    fixed = 24+np.floor((np.arange(1024)+.5)*15696/1024).astype(int)
    assert np.isin(at,fixed).all()
    # Independently rebuild all chronological group boundaries.
    ends = np.cumsum(np.repeat([512,256,128,64,16,8],16))
    parts = np.r_[0,ends]
    idx = np.searchsorted(ends,at,side='right')
    low,end = parts[idx],parts[idx+1]
    wide = end-low>=32
    original = at-at%8
    left = np.where(wide,at-at%32,original)
    limit = left+np.where(wide,32,8)
    assert (left>=low).all() and (limit<=end).all()
    assert (left<=original).all() and (original+8<=limit).all()
    assert ((original-left)<=24).all() and ((limit-original)<=32).all()
    counted.update(span=int((limit-left).sum()),wide=int(wide.sum()),fallback=int((~wide).sum()))
    assert wide.mean()>=.9
    if group=='Interrupted':
        totals = dict.fromkeys(METHODS,0)
        for i,row in enumerate(panel[group][128:]):
            start,stop = panel['source'][128+i]
            repeated = np.flatnonzero(panel['cue'][128+i]>=0)
            for j in repeated:
                target = panel['target'][128+i,j]
                s,e = left[i,j],limit[i,j]
                relevant = {t for t in range(s,e) if start<=t<stop-24 and
                            row[t]==target and lex['complete'][row[t+1]]}
                a = original[i,j]
                totals['Eight'] += int(bool(relevant.intersection(range(a,a+8))))
                totals['Full'] += int(bool(relevant))
                totals['Mean'] += int(bool(relevant))
                step = range(s+1,e,4) if wide[i,j] else range(s,e)
                totals['Stride'] += int(bool(relevant.intersection(step)))
        counted['hits'] = totals
    assert counted==layout
    return ~wide


def audit(report,prior,records,previous,panel):
    y = panel['target'][128:]
    repeated = panel['cue'][128:]>=0
    draw = np.random.default_rng(5591).integers(2048,size=(5000,2048))
    price = {}
    for group in src.GROUPS:
        current = records[group]
        original = prior[group]
        old = previous[group]
        first = original['top'][:,0]==y
        base = original['loss'][:,0]
        word = costs(old,original,y)
        now = costs(current,original,y)
        scores = price[group] = {}
        for j,name in enumerate(METHODS):
            data,top,i = (now,current['top'],j-1) if j else (word,old['top'],2)
            for shift,k in [(0,'raw'),(3,'floor')]:
                info = report[group][name][k]
                gain = base-data[:,i+shift]
                after = top[:,i+shift]==y
                close(interval(gain,draw),info['saved'])
                close(gain[repeated].mean(),info['repeated'])
                close(gain[~repeated].mean(),info['other'])
                close(-gain.min(),info['worst'])
                assert info['stories']==int((gain.sum(1)<0).sum())
                assert info['over']==int((gain<-.05-TOL).sum())
                assert info['first']==int(after.sum())
                assert info['fixed']==int((after&~first).sum())
                assert info['lost']==int((~after&first).sum())
            scores[name] = gain
            if j:
                close(interval(gain-scores['Eight'],draw),report[group][name]['extra'])
        for arm in ('Full','Stride'):
            close(interval(scores['Mean']-scores[arm],draw),report[group]['Mean']['over'+arm])
    differences = {}
    for arm,info in report['criteria'].items():
        signal = price['Interrupted'][arm]-price['Removed'][arm]
        differences[arm] = signal
        close(interval(signal,draw),info['source'])
    for name in METHODS[1:]:
        info = report['criteria'][name]
        close(interval(differences[name]-differences['Eight'],draw),info['extra_source'])
        gain = report['Interrupted'][name]['extra']
        delta = info['extra_source']
        control = [report[p][name]['floor']['saved'] for p in ('Removed','Intact')]
        decision = {}
        def judge(miss,weak):
            return 'negative' if miss else 'inconclusive' if weak else 'success'
        decision['gain'] = judge(gain[0]<.001 or delta[0]<.0005,gain[1]<=0 or delta[1]<=0)
        decision['safety'] = judge(any(x[0]<-.001 for x in control),any(x[1]<-.001 for x in control))
        assert decision==info['decision']
    assert report['decision']==report['criteria']['Full']['decision']


def main(out,root):
    proof = load(out/'setup.json')
    report = load(out/'verified.json')
    prev = root/'exp_00552/001_grid'
    old = root/'exp_00543/001_continuous'
    assert proof['f543']==digest(old/'verified.json')
    assert proof['f552']==digest(prev/'verified.json')
    for directory in (old,prev,out):
        r = load(directory/'verified.json')
        assert r==load(directory/'scores.json')
        assert r['setup']==digest(directory/'setup.json')
        for k,d in r['files'].items():
            assert digest(directory/k)==d
    for k,h in proof['code'].items():
        assert digest(src.HERE/(k+'.py'))==h
    assert proof['pilot']==digest(out/'pilot.npz') and all(t['value']==0 for t in proof['observations'])
    panel = dict(np.load(old/'panel.npz'))
    lex = dict(np.load(root/src.F534/'lex.npz'))
    assert source.check(old,root,panel,lex)==proof['support']
    prior,records,previous = {},{},{}
    for group in src.GROUPS:
        with np.load(old/(group+'-scores.npz')) as f:
            prior[group] = {k:f[k] for k in ('loss','raw','top','normal','peak')}
        old_scores = previous[group] = dict(np.load(prev/(group+'-outputs.npz')))
        fresh = records[group] = dict(np.load(out/(group+'-outputs.npz')))
        bank = 'Removed' if group=='Intact' else group
        at = np.load(prev/(bank+'-Fixed.npz'))['at'].astype(int)
        short = check_geometry(proof['coverage'][group],group,panel,lex,at)
        for j in range(3):
            for key in ('top','normal','raw','scale','peak'):
                EQ(fresh[key][:,j][short],old_scores[key][:,2][short])
            EQ(fresh['top'][:,3+j][short],old_scores['top'][:,5][short])
    audit(report,prior,records,previous,panel)
    print('F559 CPU audit passed. Positions, reach, normalized probabilities and paired decisions verified.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:3]))
