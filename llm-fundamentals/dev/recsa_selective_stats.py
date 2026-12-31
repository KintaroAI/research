"""F537. Paired costs, severity and a call-count-matched random control."""
import numpy as np

from recsa_selective_time import FAST


def decisions(row, effects, ratio):
    def status(point, certain):
        return 'negative' if not point else 'success' if certain else 'inconclusive'
    a = row['After']
    y = row['Always']
    quality = status(a['present']['saved'] >= .85*y['present']['saved'] and
                     a['balanced'] >= .80*y['balanced'] and a['over_random'][0] > 0,
                     effects['present75'][1] > 0 and effects['balanced70'][1] > 0 and
                     a['over_random'][1] > 0)
    protect = status(2*a['missing']['harmed'] <= y['missing']['harmed'] and
                     effects['cost'][0] < .005,
                     effects['harm'][1] > 0 and effects['cost'][2] < .005)
    speed = 'success' if ratio <= .80 else 'negative'
    verdict = max([quality, protect, speed], key=('success','inconclusive','negative').index)
    return dict(quality=quality, protect=protect, speed=speed, verdict=verdict)


def bootstrap(groups, values, switches, bases, names):
    """Resample pairs. Compute random expected savings anew in each stratum."""
    rng = np.random.default_rng(5371)
    m = len(names)
    assert switches.shape == (len(groups), 2, m) and bases.shape == (len(groups), 2, 2)
    columns = np.column_stack((values, switches.reshape(len(groups),-1), bases.reshape(len(groups),-1)))
    build = np.zeros((5001, values.shape[1]))
    random = np.zeros((5001, m))
    parent = np.array([int(name in FAST) for name in names])
    for g in sorted(set(groups)):
        x = columns[groups == g]
        n = len(x)
        assert n > 0
        means = np.empty((5001, x.shape[1]))
        means[0] = x.mean(0)
        for start in range(1, 5001, 100):
            draw = rng.integers(n, size=(100, n))
            counts = np.stack([np.bincount(y, minlength=n) for y in draw])
            means[start:start+100] = counts @ x / n
        build += means[:, :values.shape[1]]*n
        rates = means[:, values.shape[1]:-4].reshape(5001,2,m)
        ref = means[:, -4:].reshape(5001,2,2)
        random += n*(rates*ref[:, :, parent]).mean(1)
    return build/len(groups), random/len(groups)


def bounds(z):
    return [float(z[0]), *np.percentile(z[1:], [2.5,97.5]).tolist()]


def evaluate(a, saved):
    ix, groups = a['ix'], a['group']
    names = sorted(k[5:] for k in saved if k.startswith('call-'))
    gains = [a['suffix']-saved[k+'-cost'] for k in ('exact','approx')]
    first, second = [z.mean(1)[ix].T for z in gains]
    row, switches, values = {}, [], []
    for name in names:
        call, search = saved['call-'+name], saved['search-'+name]
        fast = int(name in FAST)
        assert not (call & ~search).any()
        score = gains[fast]*call[:,None]
        w = saved[('approx' if fast else 'exact')+'-weight']
        correct = call & (1+w[:,1:].argmax(1) == a['truth'])
        r = row[name] = dict(searched=int(search.sum()), called=int(call.sum()),
                             coverage=int((call & (a['truth']>0)).sum()), preferred=int(correct.sum()),
                             positions=float(127+(668 if fast else 985)*call.mean()))
        for tag, ids in zip(('present','missing'),ix):
            z = score[ids]
            extra = -z.sum(1)
            r[tag] = dict(saved=float(z.mean()), first=float(z[:,0].mean()),
                          harmed=int((extra > 1.e-12).sum()), calls=int(call[ids].sum()),
                          positive_cost=float(np.maximum(extra,0.).mean()),
                          over_one=int((extra > 1.).sum()), worst=float(max(extra.max(),0.)))
        switches.append(call[ix].T)
        values.append(score.mean(1)[ix].mean(0))
    after = first*saved['call-After'][ix].T
    harmed = (first[:,1] < -1.e-12/32)
    fewer = harmed & ~saved['call-After'][ix[1]]
    effect = dict(present75=after[:,0]-.75*first[:,0], balanced70=after.mean(1)-.70*first.mean(1),
                  harm=fewer.astype('f8'), cost=-after[:,1],
                  fast=(second-first).mean(1), after_vs_fast=(after-second*saved['call-Fast'][ix].T).mean(1))
    all_values = np.column_stack([*values,*effect.values()])
    z, null = bootstrap(groups, all_values, np.stack(switches,2), np.stack((first, second),2), names)
    for j,name in enumerate(names):
        row[name]['balanced'] = float(z[0,j])
        row[name]['random'] = float(null[0,j])
        row[name]['over_random'] = bounds(z[:,j]-null[:,j])
    ci = {key:bounds(z[:,len(names)+i]) for i,key in enumerate(effect)}
    exact, fast = [saved[k+'-weight'] for k in ('exact','approx')]
    change = exact[:,1:].argmax(1) != fast[:,1:].argmax(1)
    drift = dict(changed=int(change.sum()), changed_selected=int((change & saved['call-After']).sum()),
                 mean=float(abs(exact[:,0]-fast[:,0]).mean()), worst=float(abs(exact[:,0]-fast[:,0]).max()))
    return dict(arms=row, effects=ci, drift=drift, recent=float(a['suffix'].mean()),
                opportunities=int((a['truth'] > 0).sum()))
