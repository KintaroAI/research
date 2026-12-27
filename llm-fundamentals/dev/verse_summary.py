"""F103. Compare routing and writing at the passage level on fixed checkpoints."""
import json
from pathlib import Path
import sys

import numpy as np


def interval(d, rng):
    draws = rng.integers(len(d),size=(4000,len(d)))
    return [float(d.mean()),*np.quantile(d[draws].mean(1),[.025,.975]).tolist()]


def gains(out):
    results, fixed = {}, {}
    rng = np.random.default_rng(2939)
    for key in ('solo48','solo136','pair','flat','tree'):
        with np.load(out/f'{key}-10000-test.npz') as audit:
            loss,win = audit['loss'],audit['win']
        scores = loss[:,32:].mean(1,dtype=np.float64)/np.log(2)
        routed = scores[np.arange(len(win)),win]
        fixed[key] = routed
        record = dict(bpc=routed.mean(),leaves=scores.mean(0).tolist(),
                      best_solo=scores.mean(0).min(),siblings=[])
        if scores.shape[1]>1:
            for j in range(scores.shape[1]):
                hit = win==j
                diff = scores[hit,j^1]-scores[hit,j]
                record['siblings'].append(dict(n=int(hit.sum()),gain=interval(diff,rng) if hit.any() else None))
            unrestricted = loss[:,:32].mean(1).argmin(1)
            record.update(free=scores[np.arange(len(win)),unrestricted].mean(),
                          changed=int((unrestricted!=win).sum()))
        results[key] = record
    return dict(arms=results,tree_minus={k:interval(fixed['tree']-r,rng) for k,r in fixed.items()})


def changed_decisions(out):
    """For each real handover, ask how the previous writer scored that same next character."""
    with np.load(out/'tree.1-real.npz') as a:
        choices = a['routes']
        cost = a['cost']
        target = a['ids']
    losses = []
    for j in range(4):
        with np.load(out/f'tree.leaf{j}-real.npz') as a:
            np.testing.assert_array_equal(target,a['ids'])
            p = np.take_along_axis(a['probs'],target[...,None],axis=2)
            losses.append(-np.log2(p[:,:,0].astype(float)))
    losses = np.stack(losses,axis=-1)
    row,t = np.where(choices[:,1:]!=choices[:,:-1])
    old = choices[row,t]
    new = choices[row,t+1]
    delta = losses[row,t+1,old]-losses[row,t+1,new]
    kicked = ~np.isfinite(cost[row,t+1,old])
    summary = {}
    for title,mask in [('all',old!=new),('old_eligible',~kicked),('old_excluded',kicked),
                       ('between_pairs',old//2!=new//2),('within_pair',old//2==new//2)]:
        gain = delta[mask]
        summary[title] = dict(n=len(gain),helped=int((gain>0).sum()),
                              mean=gain.mean() if len(gain) else None)
    return summary


def rolling(out):
    writing = json.loads((out/'writing.json').read_text())
    rng = np.random.default_rng(2940)
    row_means = {}
    summary = {}
    for name,arm in writing['arms'].items():
        with np.load(out/f'{name}-real.npz') as audit:
            y,p = audit['ids'],audit['probs']
            x = -np.log2(np.take_along_axis(p,y[...,None],axis=-1).squeeze(-1).astype(float))
            row_means[name] = x.mean(1)
            np.testing.assert_allclose(x.mean(),arm['rolling_bpc'])
            real_changes = int((np.diff(audit['routes'])!=0).sum())
        with np.load(out/f'{name}-generated.npz') as audit:
            w = audit['routes']
            a = np.isfinite(audit['cost']).sum(-1)
            changes = np.diff(w)!=0
            summary[name] = dict(real_bpc=x.mean(),real_changes=real_changes,
                                 prefix_evals=int(a.sum()), changes=int(changes.sum()),
                                 open=int((a==4).sum()),choices=int((a>0).sum()),
                                 cross_pair=int((np.diff(w//2)!=0).sum()),
                                 almost_locked=int((changes.sum(1)<=1).sum()))
    return dict(arms=summary,tree_minus={k:interval(row_means['tree.1']-r,rng) for k,r in row_means.items()})


if __name__=='__main__':
    root = Path(sys.argv[1])
    report = dict(fixed=gains(root),rolling=rolling(root),changes=changed_decisions(root))
    (root/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report['fixed'],indent=2))
