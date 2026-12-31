"""F576. Matched half quotas with equal stream weights and independent attribution."""
import numpy as np

from recsa_repeatread_stats import draws,interval
from recsa_sharedprice_stats import outcome
from recsa_selectread_stats import measure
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
    # Reuse F573's loss, exact quotas, padding accounting and story-pair arithmetic.
    # Its matched random control for Half is the same fixed schedule used here.
    mapped = {('RandomHalf' if k=='Random' else k):v for k,v in traces.items()}
    base = measure(a,{k:v['take'] for k,v in mapped.items()},mapped)
    rows = base['rows']
    rows['Random'] = rows.pop('RandomHalf')
    values = {k:(a['recent']-v['cost'])[a['pairs']].mean((0,2)) for k,v in traces.items()}
    draw = draws()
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
    return dict(baseline=base['baseline'],rows=rows,versus=contrast,status=status,
                added=outcome(lo[0]>0,lo[1]>0),decision=status['Visible'])
