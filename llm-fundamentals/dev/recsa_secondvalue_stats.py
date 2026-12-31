"""F576. Matched half quotas with equal stream weights and independent attribution."""
import numpy as np

from recsa_repeatread_stats import draws,interval
from recsa_sharedprice_stats import outcome,summary
from recsa_selectread_stats import accounting
from recsa_secondvalue_model import RULES


def verdict(row):
    ci = row['effects']
    ok = row['retained']>=.95 and ci['advantage'][0]>0
    safe = ci['extra'][0]<=.001 and ci['harm'][0]<=.02
    actual = row['work']['batches']['64']
    cheap = min(actual['hidden_saved'],actual['output_saved'])>=.15
    clear = ci['extra'][2]<.002 and ci['above90'][1]>0 and ci['advantage'][1]>0
    return outcome(ok and safe and cheap,clear)


def compare(a,traces):
    ix = a['pairs']
    draw = draws()
    gains = {k:(a['recent']-t['cost'])[ix] for k,t in traces.items()}
    both,first = gains['Both'].mean(2),gains['First'].mean(2)
    assert both.mean()>0
    first_hit,second_hit = a['hit'][ix[0]].T
    values,rows = {},{}
    for k,t in traces.items():
        selected = t['take'][ix]
        row = rows[k] = summary(gains[k])
        d = gains[k].mean(2)
        values[k] = d.mean(0)
        row['retained'] = float(d.mean()/both.mean())
        row['work'] = accounting(t['take'],t['counts'])
        row['calls'] = selected.sum(1).tolist()
        skipped = second_hit & ~selected[0]
        loss = (both[0]-d[0])[skipped]
        row['hits'] = dict(first=int(first_hit.sum()),second=int((second_hit&selected[0]).sum()),
                           skipped=int(skipped.sum()),sum_bits=float(loss.sum()*32),
                           mean_extra=float(loss.mean()) if len(loss) else None)
        effects = dict(saved=values[k],above90=(d-.90*both).mean(0),extra=both[1]-d[1],
                       harm=(d[1]<0)*1.-(both[1]<0),vs_first=(d-first).mean(0),vs_both=(d-both).mean(0))
        row['effects'] = {n:interval(x,draw) for n,x in effects.items()}
    expected = (values['First']+values['Both'])/2
    status = {}
    for k in RULES:
        assert np.all(traces[k]['counts']==traces['Random']['counts'])
        row = rows[k]
        row['effects'].update(random=interval(expected,draw),
                              advantage=interval(values[k]-expected,draw),
                              sampled=interval(values[k]-values['Random'],draw))
        status[k] = verdict(row)
        adv = row['effects']['advantage']
        row['selection'] = outcome(adv[0]>0,adv[1]>0)
    contrast = {k:interval(values['Visible']-values[k],draw) for k in RULES if k!='Visible'}
    lo = contrast['Rank']
    return dict(baseline=float(a['recent'].mean()),rows=rows,versus=contrast,status=status,
                added=outcome(lo[0]>0,lo[1]>0),decision=status['Visible'])
