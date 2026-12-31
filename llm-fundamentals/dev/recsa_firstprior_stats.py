"""F580. Separate any benefit of calibration from meeting the fixed F576 target."""
import numpy as np
from recsa_firstprior_data import ARMS
from recsa_repeatread_stats import draws,interval
from recsa_secondvalue_stats import verdict
from recsa_sharedprice_stats import summary,outcome


def assess(a,p,first):
    ix = a['ix']
    recent = a['view'][:,0]
    saved = {k:(recent-np.where(a['take'][k][:,None],a['both'],first))[ix] for k in ARMS}
    both = (recent-a['both'])[ix].mean(2)
    assert both.mean()>0
    all_first = saved['First'].mean(2)
    expected = (both+all_first)/2
    random = saved['Random'].mean(2)
    sample = draws()
    rows,status = {},{}
    for k,x in saved.items():
        use = a['take'][k]
        before = (recent-a['original'][k])[ix]
        d = x.mean(2)
        row = rows[k] = summary(x)
        row.update(retained=float(d.mean()/both.mean()),work=a['work'][k],
                   first_weight=float(p[~use].mean()),single=int((~use).sum()))
        change = (x-before).mean(2)
        old_harm = before.sum(2)<0
        effects = dict(gain=change.mean(0),first=(x-before)[:,:,0].mean(0),
                       present=change[0],missing=change[1],harm_change=(d[1]<0)*1.-old_harm[1],
                       above90=(d-.90*both).mean(0),harm=(d[1]<0)*1.-(both[1]<0),
                       extra=both[1]-d[1],advantage=(d-expected).mean(0),sampled=(d-random).mean(0))
        ci = row['effects'] = {name:interval(v,sample) for name,v in effects.items()}
        if k in ('Visible','Address'):
            quality = verdict(row)
            improved = outcome(ci['gain'][0]>0,ci['gain'][1]>0)
            checks = (quality,improved)
            status[k] = dict(improved=improved,target=quality,
                             decision=outcome('negative' not in checks,'inconclusive' not in checks))
    return dict(rows=rows,status=status,expected=float(expected.mean()))
