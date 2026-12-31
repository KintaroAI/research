"""F533. Keep the matched Early and Later stories together in every estimate."""
import numpy as np
from recsa_openstats import counts,strict

MODES = ('Mean','Residual','Damaged')
ORDERS = ('Raw','Key')
DRAWS = np.random.default_rng(5331).integers(192,size=(5000,192))


def interval(d):
    return [int(d.sum()),*np.percentile(d[DRAWS].sum(1),[2.5,97.5]).tolist()]


def effect(x,y):
    e,l = (x.astype(int)-y).reshape(-1,2).T
    return dict(total=interval(e+l),early=interval(e),later=interval(l),difference=interval(e-l),
                same=counts(x&y),added=counts(x&~y),lost=counts(~x&y))


def decision(delta,work,base,min_gain):
    if delta['total'][0]<min_gain or delta['later'][0]<0 or work*100>base*102:
        return 'negative'
    return 'success' if delta['total'][1]>0 else 'inconclusive'


def table(a):
    rows,flags = {},{}
    answer = strict(a['Oracle_scores'])
    for m in ('Age4','Oracle',*(k+s for k in (*MODES,'Scan') for s in ORDERS)):
        row,seen = {},{}
        if m not in ('Age4','Oracle'):
            lists = a[m+'_idx']
            selected = a['positions'][lists]
            ok = selected//8==a['cue'][:,None]//8
            seen.update(first_hit=ok[:,0],eight=ok.any(1),exact=selected[:,0]==a['cue'],
                        oracle_hit=answer&ok[:,0],oracle_beam=answer&ok.any(1))
            winner = a['Scan'+m[-3:]+'_idx'][:,0]
            seen['scan_leaf'] = (lists==winner[:,None]).any(1)
        if not m.startswith('Damaged'):
            win = strict(a[m+'_scores'])
            good = a[m+'_first']==a['tgt']
            seen.update(wins=win,both=good.all(1))
            row['first'] = [int(good.sum()),int(good[::2].sum()),int(good[1::2].sum())]
            if 'first_hit' in seen:
                right = seen['first_hit']
                seen.update(miss_win=win&~right,unused=~win&right)
                for suffix in ('_scores','_first'):
                    np.testing.assert_array_equal(a[m+suffix][right],a['Oracle'+suffix][right])
        row.update({key:counts(v) for key,v in seen.items()})
        rows[m],flags[m] = row,seen
    return rows,flags


def compare(a):
    rows,seen = table(a)
    work = {m:int(a[m+'_work'].sum()) for m in MODES}
    work['Scan'] = len(a['positions'])
    change,result = {},{}
    for s in ORDERS:
        for m in ('Mean','Residual'):
            tag = m+s
            x = seen[tag]
            for k in ('wins','first_hit','both'):
                rows[tag]['same_scan_'+k] = counts(x[k]&seen['Scan'+s][k])
            if s=='Key':
                change[m+'Correction'] = {k:effect(x[k],seen[m+'Raw'][k])
                                           for k in ('first_hit','wins','both')}
        change[s] = {k:effect(seen['Residual'+s][k],seen['Mean'+s][k])
                     for k in ('eight','first_hit','wins','both')}
        for key,limit in [('eight',15),('first_hit',10),('wins',8)]:
            if s=='Raw' or key!='eight':
                result[s+key] = decision(change[s][key],work['Residual'],work['Mean'],limit)
    return dict(rows=rows,work=work,change=change,decision=result)
