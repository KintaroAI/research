"""F573. Paired within-story and within-arrival-stream utility and work."""
import numpy as np
from recsa_repeatread_stats import draws,interval
from recsa_sharedprice_stats import summary,outcome
from recsa_selectread_read import charge


def accounting(take,meters):
    n = len(take)
    eq = np.testing.assert_array_equal
    loads = {}
    for width in (32,64,128):
        calls = take.reshape(-1,width).sum(1)
        padded = (calls+31)//32*32
        if width==64:
            eq(meters,np.column_stack((calls,padded,*charge(64,padded))))
        count = int(padded.sum())
        hidden,output = charge(n,count)
        loads[str(width)] = dict(padded=count,hidden=hidden,output=output,
                                 hidden_saved=1-hidden/(n*637),output_saved=1-output/(n*352))
    return dict(calls=int(take.sum()),batches=loads)


def verdict(row,effects):
    work = row['work']['batches']['64']
    useful = row['retained']>=.95
    safe = effects['extra'][0]<=.001 and effects['harm'][0]<=.02
    cheap = min(work['hidden_saved'],work['output_saved'])>=.15
    clear = effects['above90'][1]>0 and effects['extra'][2]<.002
    return outcome(useful and safe and cheap,clear)


def measure(a,mask,traces):
    ix = a['pairs']
    values = {k:(a['recent']-trace['cost'])[ix] for k,trace in traces.items()}
    gains = {k:x.mean(2) for k,x in values.items()}
    both,first = gains['Both'],gains['First']
    assert both.mean()>0
    first_hit,second_hit = a['hit'][ix[0]].T
    rows = {}
    draw = draws()
    status = {}
    for name,m in mask.items():
        held = m[ix]
        d = gains[name]
        row = rows[name] = summary(values[name])
        row['retained'] = float(d.mean()/both.mean())
        row['work'] = accounting(m,traces[name]['counts'])
        skipped = ~held[0]&second_hit
        lost = (both[0]-d[0])[skipped]
        row['hits'] = dict(first=int(first_hit.sum()),second=int((held[0]&second_hit).sum()),
                           skipped=int(skipped.sum()),sum_bits=float(lost.sum()*32),
                           mean_extra=float(lost.mean()) if skipped.any() else None)
        row['calls'] = held.sum(1).tolist()
        effects = dict(saved=d.mean(0),above90=(d-.90*both).mean(0),extra=both[1]-d[1],
                       harm=(d[1]<0)*1.-(both[1]<0),vs_first=(d-first).mean(0),
                       vs_both=(d-both).mean(0))
        if name in ('Gap','Half'):
            prob = np.repeat(m.reshape(-1,64).mean(1),64)[ix]
            expected = first*(1-prob)+both*prob
            effects.update(random=expected.mean(0),advantage=(d-expected).mean(0),
                           sampled=(d-gains['Random'+name]).mean(0))
        ci = row['effects'] = {k:interval(x,draw) for k,x in effects.items()}
        if 'advantage' in ci:
            row['selection'] = outcome(ci['advantage'][0]>0,ci['advantage'][1]>0)
        if name in ('Gap','Half','First'):
            status[name] = verdict(row,ci)
    return dict(baseline=float(a['recent'].mean()),rows=rows,status=status,decision=status['Gap'])
