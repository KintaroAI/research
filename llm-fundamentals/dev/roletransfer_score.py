"""F302. F297 held-name readouts on one root, F300 opening and assisted controls."""
import numpy as np

import handoff_panel as cases
import handoff_search as old
import roleprobe_panel as folds
import roleprobe_score as ridge
import unfold_role as unfold

ARMS = ('Reference','Uniform','Freeze')
METHODS = (*unfold.NAMES,'LegacyExpanded','LegacyIsolated')
FLAGS = ('arguments','invalid','roles_only','noun_slot','syntax','first','last','exact')


def learn(fit,bank):
    """No evaluation cases or readbacks. Hold out the two names together in every field."""
    vectors = {s:unfold.vectors(bank[s]) for s in 'qpe'}
    result = {}
    for h in range(8):
        pairs = folds.train_pairs(h)
        assert len(pairs)==84
        for j,side in enumerate('qpe'):
            rows = folds.fold_rows(side,h)
            assert len(rows)==(2688 if side=='q' else 5376)
            result[f'{h}_{side}'] = ridge.learn(vectors[side][rows],fit['shuffles'][:,j][:,pairs])
    return result


def fingerprints(weights):
    return {k:ridge.fingerprint(v) for k,v in weights.items()}


def local(query,other):
    return ridge.compatibility(query,other)[0][9:18]


def assignments(margins):
    """One assisted vote per object per episode. Average signed margins before thresholding."""
    assert margins.ndim==4 and margins.shape[-2:]==(2,4)
    # Canonical order of sources is role x object. Each object has two transfers.
    return margins.reshape(*margins.shape[:2],2,2,2).mean((2,3))


def credits(margins):
    result = {}
    for name,gap in margins.items():
        assisted = assignments(gap)
        result[name] = ridge.credit(gap)
        result[name+'_pair'] = ridge.credit(assisted)
    # Shared stored backgrounds cancel in a forward choice and a two-sided assignment.
    # They need not cancel in a single reverse choice.
    np.testing.assert_array_equal(result['Stored'][:,:,0],result['Isolated'][:,:,0])
    np.testing.assert_array_equal(result['Stored_pair'],result['Isolated_pair'])
    return result


def predict(a,packets,weights,legacy):
    """Blind views have no event index. The Located diagnostic is evaluated separately."""
    vectors = {s:unfold.vectors(packets[s]) for s in 'qpe'}
    children = {k:unfold.vectors(packets[k]).reshape(-1,4,512) for k in ('Stored','Expanded','Retyped')}
    gaps = {name:np.full((9,1536,2,4),np.nan) for name in METHODS}
    for h in range(8):
        where = np.flatnonzero(a['cells'][:,1]==h)
        assert len(where)==192
        qi,pi,ei = (a[k+'i'][where] for k in 'qpe')
        def record(name,sim):
            gaps[name][:,where] = ridge.margins(sim,a['oq'][where],a['op'][where])
        for label,bank in [('',weights),('Legacy',legacy)]:
            tq,te = bank[f'{h}_q'],bank[f'{h}_e']
            q = ridge.project(tq,vectors['q'],qi)
            isolated = ridge.project(te,vectors['e'],ei)
            record(label+'Isolated',local(q,isolated))
            scores = unfold.child_scores(q,te,children['Expanded'],pi)
            record(label+'Expanded',unfold.choose(scores))
            if label:
                continue
            record('Direct',local(q,ridge.project(bank[f'{h}_p'],vectors['p'],pi)))
            record('Transfer',local(q,ridge.project(te,vectors['p'],pi)))
            for name in ('Stored','Retyped'):
                record(name,unfold.choose(unfold.child_scores(q,te,children[name],pi)))
            record('Located',unfold.choose(scores,a['cells'][where,4]))
    return gaps,credits(gaps)


def field_rows(side,truth,pred,parser):
    """Read five slots. A corrupt noun must not hide a still-correct transfer direction."""
    i = 1 if side=='q' else 4
    expected,ok = parser.fields(side,truth)
    assert ok.all()
    actual,valid = parser.fields(side,pred)
    arguments = valid&(actual==expected).all(1)
    fixed = pred.copy()
    fixed[:,i+4] = truth[:,i+4]
    role,row_ok = parser.fields(side,fixed)
    roles = row_ok&(role[:,:2]==expected[:,:2]).all(1)
    fixed[:,[i,i+6]] = truth[:,[i,i+6]]
    syntax = parser.fields(side,fixed)[1]
    hit = pred==truth
    assert np.array_equal(arguments,roles&hit[:,i+4])
    return np.column_stack([arguments,~valid,roles,hit[:,i+4],syntax,hit[:,i],hit[:,i+6],hit.all(1)])


def evaluate_fields(a,packets,parser):
    flags,report = {},{}
    for s in 'qpe':
        truth = cases.event(a,s,a[s])
        decoded = packets['read_'+s]
        assert decoded.shape==a[s].shape and decoded.dtype==np.uint16 and decoded.max()<10000
        actual = cases.event(a,s,decoded)
        got = flags[s] = field_rows(s,truth,actual,parser)
        rec = report[s] = dict(zip(FLAGS,got.mean(0).tolist(),strict=True))
        i = 1 if s=='q' else 4
        names = [i,i+6]
        rec.update(n=len(truth),correct=int(got[:,0].sum()),event_tokens=float((actual==truth).mean()),
                   tokens=float((a[s]==decoded).mean()),names={})
        for word,token in zip(cases.ACTORS,parser.actor,strict=True):
            original = truth[:,names]==token
            assert original.sum()*8==len(truth)
            n = int(((actual[:,names]==token)&original).sum())
            rec['names'][word] = dict(n=int(original.sum()),correct=n)
    return flags,report


def canonical(a,side):
    which = a['oq' if side=='q' else 'op']
    index = np.take_along_axis(a[side+'i'],which.argsort(1),axis=1)
    count = np.bincount(index.ravel())
    assert len(count)==len(a[side])
    if side=='e':
        # An initial event starts with 'At'. The other three slots
        # share the same event starting with ' At' (handoff_panel.texts).
        np.testing.assert_array_equal(count[index],np.broadcast_to(
            np.where(a['cells'][:,4:5]==0,2,6),index.shape))
        assert np.count_nonzero(count==2)==np.count_nonzero(count==6)==768
    else:
        assert count.min()==count.max()
    return index


def reversal_check(a):
    """Each assisted 2 x 2 test must change exactly the two actor slots on either side."""
    for s in 'qpe':
        index = canonical(a,s)
        rows = cases.event(a,s,a[s])[index]
        i = 1 if s=='q' else 4
        changed = rows[:,:2].copy()
        changed[:,:,[i,i+6]] = changed[:,:,[i+6,i]]
        np.testing.assert_array_equal(changed,rows[:,2:])
        assert np.all(rows[:,:,i]!=rows[:,:,i+6])
        if s=='p':
            blocks = a[s][index].reshape(len(index),4,4,16)
            agree = (blocks[:,:2]==blocks[:,2:]).all(-1)
            np.testing.assert_array_equal(~agree,np.arange(4)==a['positions'][index[:,:2],None])


def stats(rows):
    """Allow signed gains as well as scores. All actor and noun blocks stay intact."""
    assert rows.shape==(1536,)
    d = dict(**old.interval(rows),**old.strata(rows))
    d['withheld'] = float(np.mean(d['position'][1::2]))
    return d


def directed(x):
    assert x.shape==(1536,2,4)
    return dict(**stats(x.mean((1,2))),forward=float(x[:,0].mean()),backward=float(x[:,1].mean()))


def summarize(a,flags,votes):
    ordinary = unfold.summarize({k:votes[k] for k in unfold.NAMES})
    legacy,assisted = {},{}
    for name in METHODS:
        v = votes[name]*.5
        if name.startswith('Legacy'):
            legacy[name] = dict(**ridge.details(v[0]),damaged_max=float(v[1:].mean((1,2,3)).max()))
        hits = votes[name+'_pair']*.5
        scores = hits[0].mean(1)
        assisted[name] = dict(**stats(scores),ties=int((hits[0]==.5).sum()),
                              damaged_max=float(hits[1:].mean((1,2)).max()),
                              over_ordinary=old.interval(scores-v[0].mean((1,2))))
    for name in ('Expanded','Isolated'):
        gap = (votes[name][0].astype(float)-votes['Legacy'+name][0])*.5
        legacy['refit_gain_'+name] = old.interval(gap.mean((1,2)))
    expanded = votes['Expanded'][0]*.5
    available = np.stack([flags[s][canonical(a,s),0] for s in 'pq'],axis=1)
    # A wrong choice never receives credit even when both destinations decode correctly.
    opened = expanded*available
    baseline = available*.5
    joint = dict(**directed(opened),uniform=float(baseline.mean()),
                 gain=old.interval((opened-baseline).mean((1,2))))
    args = available[:,0].astype(float)
    assert args.mean()==flags['p'][:,0].mean()
    pair_gap = (votes['Expanded_pair'][0].astype(float)-votes['Located_pair'][0])*.5
    summary = dict(ordinary=ordinary,legacy=legacy,assisted=assisted,
                   assisted_over_located=old.interval(pair_gap.mean(1)),joint=joint,
                   arguments=stats(args.mean(1)))
    rows = dict(arguments=flags['p'][:,0],roles_only=flags['p'][:,2],expanded=expanded,joint=opened)
    return summary,rows


def compare(a,reference,current):
    delta = {}
    for key in ('arguments','roles_only'):
        old_flags,new_flags = reference[key],current[key]
        difference = new_flags.astype(float)-old_flags
        scores = difference[canonical(a,'p')].mean(1)
        delta[key] = dict(**stats(scores),fixed=int((new_flags&~old_flags).sum()),
                          damaged=int((old_flags&~new_flags).sum()))
    for key in ('expanded','joint'):
        delta[key] = directed(current[key]-reference[key])
    return delta


def decision(steps,delta,expanded):
    text,scores = (delta[k] for k in ('arguments','expanded'))
    gates = dict(completed=steps==30000,arguments=text['estimate']>=.10,
                 argument_bound=text['ci95'][0]>0,expanded=scores['estimate']>=.05,
                 expanded_bound=scores['ci95'][0]>0,
                 direction=min(expanded['forward'],expanded['backward'])>.5,
                 order=min(expanded['same'],expanded['opposite'])>.5,
                 withheld=expanded['withheld']>.5,
                 damaged=expanded['estimate']-expanded['damaged_max']>=.05-1e-12)
    points = all(v for k,v in gates.items() if not k.endswith('_bound'))
    result = ('inconclusive' if not gates['completed'] else 'negative' if not points else
              'success' if all(gates.values()) else 'inconclusive')
    return dict(checks=gates,decision=result)
