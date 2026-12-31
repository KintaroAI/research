"""F531. Pair each question once and keep timing variation separate."""
import numpy as np
from recsa_stream_read import NAMES, WORK


def route(bank, selected, stops, block):
    address = np.full((2, len(selected)), -1, dtype='i8')
    for k, rows in enumerate(bank):
        loc = {v: i for i, v in enumerate(rows)}
        address[k] = [loc.get(v, -1) for v in selected]
    assert (address.min(0) == -1).all() and (address.max(0) >= 0).all()
    wave = np.asarray(stops)[np.searchsorted(np.asarray(stops)*block, address.max(0), side='right')]
    return address, wave


def decision(gain, harm, matched, speed):
    if gain[0] < .001 or harm[0] >= .005:
        quality = 'negative'
    elif gain[1] <= 0 or harm[2] >= .005:
        quality = 'inconclusive'
    else:
        quality = 'success'
    return dict(forecast=quality, practical=quality if matched <= 1.10 else 'negative',
                pricing='success' if speed <= .90 else 'negative')


def intervals(delta, bank, wave):
    rng = np.random.default_rng(5312)
    # Joint rows are in canonical story order, paired across source condition.
    draws = np.zeros((5000, delta.shape[1]))
    for b in (0, 1):
        for k in sorted(set(wave)):
            x = delta[(bank == b) & (wave == k)]
            assert len(x) > 0
            for i in range(0, len(draws), 100):
                draws[i:i+100] += x[rng.integers(len(x), size=(100, len(x)))].sum(1)
    return np.vstack([delta.mean(0), np.quantile(draws/len(delta), [.025, .975], axis=0)]).T.tolist()


def evaluate(scores, priors, final, address, wave, new):
    # Scores and priors are bank x story x {...}. No timeline questions are duplicates.
    bank = address.argmax(0)
    ix = np.arange(len(bank))
    src = address.max(0)
    top = (final[bank, ix] == src[:, None]).any(1)
    reference = scores['Recent']
    np.testing.assert_array_equal(reference[0], reference[1])
    results = dict(recent=float(reference.mean()), opportunities=int(top.sum()))
    gains, arms = {}, {}
    for name in NAMES:
        z = reference-scores[name]
        a = z[bank, ix]
        b = z[1-bank, ix]
        v = np.stack((a, b), axis=1).mean(-1)
        gains[name] = v
        row = dict(balanced=float(v.mean()), positions=WORK[name],
                   new=float(v[new].mean()), by_wave={str(k): float(v[wave == k].mean())
                                                    for k in sorted(set(wave))})
        if name != 'Recent':
            rank = np.zeros(len(bank), 'i8') if name == 'First' else priors[name][bank, ix, 1:].argmax(1)
            row['preferred'] = int((final[bank, ix, rank] == src).sum())
        for side, values in [('present', a), ('missing', b)]:
            row[side] = dict(saved=float(values.mean()), first=float(values[:, 0].mean()),
                             harmed=int((values.sum(1) < -1.e-12).sum()))
        arms[name] = row
    effects = dict(Two=(gains['Two']-gains['Soft']).mean(1), extra=-gains['Two'][:, 1],
                   Single=(gains['Single']-gains['Soft']).mean(1),
                   Three=(gains['Three']-gains['Two']).mean(1),
                   Linear=(gains['Linear']-gains['Three']).mean(1))
    results['effects'] = dict(zip(effects, intervals(np.column_stack(list(effects.values())), bank, wave)))
    results['arms'] = arms
    return results


def times(log):
    by_arm = {}
    totals = {}
    for name in NAMES:
        elapsed = np.asarray([[round_[name][i]['seconds'] for i in range(2)] for round_ in log])
        assert elapsed.shape == (8, 2) and elapsed.min() > 0 and np.isfinite(elapsed).all()
        x = totals[name] = elapsed.sum(1)
        stages = np.asarray([[round_[name][i]['stages'] for i in range(2)] for round_ in log]).sum(1)
        row = dict(seconds=float(np.median(x)), low=float(x.min()), high=float(x.max()),
                   stages=np.median(stages, 0).tolist(), remaining=float(np.median(x-stages.sum(1))))
        by_arm[name] = row
    by_arm['ratios'] = {name: float(np.median(totals[name]/totals[base]))
                        for name, base in [('Two','Soft'), ('Soft','Legacy'),
                                           ('Three','Soft'), ('Linear','Soft'), ('Single','Soft')]}
    return by_arm


def drift(values):
    error = {}
    for key in ('observed', 'reference'):
        exact = values[key]
        single = values['single_'+key]
        z = np.abs(exact-single)
        error[key] = dict(changed=int((z > 0).sum()), mean=float(z.mean()), worst=float(z.max()))
    error['rank'] = int((values['Single'][..., 1:].argmax(-1) != values['Soft'][..., 1:].argmax(-1)).sum())
    error['accept'] = int((values['Single'][..., 0] != values['Soft'][..., 0]).sum())
    error['any'] = int((values['Single'] != values['Soft']).any(-1).sum())
    return error
