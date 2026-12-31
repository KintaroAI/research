"""F552. Accounting on exactly the F543 histories and original unmodified forecasts."""
import numpy as np
from recsa_gridindex import ARMS,coverage
from recsa_contmeasure import confidence
from recsa_contstory import GROUPS,REPORT
from recsa_gridread import costs
from recsa_protect import TOL

METHODS = ('Word',*ARMS)


def decide(main,contrast,left,source,removed,intact,work):
    def label(ok,certain):
        return 'negative' if not ok else 'success' if certain else 'inconclusive'
    return dict(retention=label(main>=0 and contrast>=0,left>0 and source>0),
                safety=label(min(removed[0],intact[0])>=-.001,min(removed[1],intact[1])>=-.001),
                work=label(work<=1.05,True))


def fixtures():
    ok = [.01,0.]
    fail = [-.0011,-.0012]
    close = [-.001,-.0012]
    assert set(decide(0.,0.,.01,.1,ok,ok,1.05).values())=={'success'}
    assert set(decide(-.01,0.,.01,.1,ok,fail,1.051).values())=={'negative'}
    assert decide(0.,0.,.01,0.,close,ok,1.)==dict(retention='inconclusive',safety='inconclusive',work='success')
    assert decide(0.,-.01,.01,.1,ok,ok,1.)['retention']=='negative'
    assert decide(.1,.1,.01,.1,ok,close,1.)['safety']=='inconclusive'
    draw = np.array([[0,1],[1,0]])
    assert confidence(np.repeat([[1.],[2.]],128,1),draw)==[1.5]*3
    return 6


def row(gain,base,top,target,events,draw):
    before = base==target
    correct = top==target
    return dict(saved=confidence(gain,draw),first=int(correct.sum()),
                fixed=int((~before&correct).sum()),lost=int((before&~correct).sum()),
                worse=int((gain<0).sum()),over=int((gain<-.05-TOL).sum()),
                worst=float(-gain.min()),stories=int((gain.sum(1)<0).sum()),
                repeated=float(gain[events].mean()),other=float(gain[~events].mean()))


def evaluate(panel,lex,word,lookup,archive):
    draw = np.random.default_rng(5521).integers(REPORT,size=(5000,REPORT))
    events = panel['cue'][128:]>=0
    y = panel['target'][128:]
    result = {g:{} for g in GROUPS}
    g = {}
    for group in GROUPS:
        baseline = word[group]
        t0 = baseline['top'][:,0]
        base = baseline['loss'][:,0]
        combined = archive[group]
        assert combined['error'].max()<=TOL and combined['worst'].max()<=.05+TOL
        arm_cost = costs(combined,baseline)
        gains = g[group] = {}
        for j,arm in enumerate(METHODS):
            if arm=='Word':
                raw,safe = (baseline['loss'][:,i] for i in (2,4))
                first,protected = (baseline['top'][:,i] for i in (2,4))
                prior = baseline
                at = prior['at'][:,1]
            else:
                raw,safe = arm_cost[:,j-1],arm_cost[:,j+2]
                first,protected = combined['top'][:,j-1],combined['top'][:,j+2]
                prior = lookup[group][arm]
                at = prior['at']
            old = gains[arm] = base-safe
            rows = result[group][arm] = dict(raw=row(base-raw,t0,first,y,events,draw),
                     floor=row(old,t0,protected,y,events,draw),
                     work=int(prior['work'].sum()),nodes=int(prior['nodes'].sum()),
                     centers=int(prior['count'].sum()),agrees=int((at//8==baseline['at'][:,1]//8).sum()))
            assert rows['floor']['over']==0
            if group=='Interrupted':
                rows.update(coverage(panel,lex,baseline['count'],arm,at))
            if j:
                rows['previous'] = confidence(old-gains[METHODS[j-1]],draw)
    ratios = {}
    inter,removed,_ = GROUPS
    source = {arm:g[inter][arm]-g[removed][arm] for arm in METHODS}
    word_gain = g[inter]['Word']
    assert word_gain.mean()>0 and source['Word'].mean()>0
    for k in ARMS:
        gain = g[inter][k]
        signal = source[k]
        worst = max(result[p][k]['work']/result[p]['Word']['work'] for p in GROUPS)
        row_data = ratios[k] = dict(source=confidence(signal,draw),
              gain_ratio=float(gain.mean()/word_gain.mean()),
              source_ratio=float(signal.mean()/source['Word'].mean()),
              margin=confidence(gain-.7*word_gain,draw),specific=confidence(signal-.7*source['Word'],draw),
              work_ratio=worst)
        row_data['decision'] = decide(gain.mean()-.8*word_gain.mean(),
                         signal.mean()-.8*source['Word'].mean(),row_data['margin'][1],
                         row_data['specific'][1],result['Removed'][k]['floor']['saved'],
                         result['Intact'][k]['floor']['saved'],worst)
    result['criteria'] = ratios
    result['decision'] = ratios['Fixed']['decision']
    return result
