"""F508. Freeze equal-width opening comparisons before reading the other stories."""
import numpy as np

NAMES = ('Full','Search8','Search16','Recent16')


def wins(z):
    return ((z[:,0,0]>z[:,0,1]) & (z[:,1,1]>z[:,1,0])).astype(int)


def paired(x):
    idx = np.random.default_rng(5081).integers(len(x),size=(5000,len(x)))
    return [float(x.mean()),*np.quantile(x[idx].mean(1),[.025,.975]).tolist()]


def grade(point,verified):
    return 'negative' if not point else 'success' if verified else 'inconclusive'


def passes(t):
    ok = t['overlap'][0]>=0 and t['extra'][0]<.02 and t['error'][0]<.005
    bound = t['extra'][2]<.02 and t['error'][2]<.005
    return dict(standard=grade(ok,bound),strict=grade(ok,bound and t['overlap'][1]>0))


def summary(a):
    full = wins(a['Full_scores'])
    n = len(full)
    rows,checks = {},{}
    for arm in NAMES:
        w = wins(a[arm+'_scores'])
        cost = a[arm+'_bits']
        ok = a[arm+'_choice']==a['target']
        held = w*full
        row = dict(bits=float(cost.mean()),correct=int(ok.sum()),first=int((a[arm+'_first']==a['tgt']).sum()),
                   pairs=int(w.sum()),held=int(held.sum()),lost=int((full-held).sum()),
                   overlap=paired((10*held-9*full)*n),
                   extra=paired((cost-a['Full_bits']).mean(1)),
                   error=paired(((a['Full_choice']==a['target']).astype(float)-ok).mean(1)))
        if arm!='Full':
            opened = (a[arm+'_leaves']==a['cue'][:,None,None,None,None]).any((2,3,4))
            row['both'] = int(opened.all(1).sum())
        rows[arm] = row
        checks[arm] = passes(row)
    dist = paired((wins(a['Search16_scores'])-wins(a['Recent16_scores']))*n)
    price = paired((a['Search16_bits']-a['Recent16_bits']).mean(1))
    gain = paired((a['Search8_bits']-a['Search16_bits']).mean(1))
    ok = checks['Search16']['standard']
    return dict(rows=rows,checks=checks,dist=dist,extra=price,gain=gain,
                content=grade(ok!='negative' and dist[0]>=20 and price[0]<.02,
                              ok=='success' and dist[1]>0 and price[2]<.02),
                width=grade(gain[0]>=.01 and rows['Search16']['held']>=rows['Search8']['held'],gain[1]>0))
