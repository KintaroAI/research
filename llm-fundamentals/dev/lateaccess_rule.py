"""F490. Grant one prospective second chance. Keep all earlier costs."""
import numpy as np

from silence_rule import read

EARLY = ('Soft', 'Silent', 'Recalibrated', 'Selective')
LATER = ('Late', 'Rotate', 'LateSoft')
POLICIES = EARLY + LATER
PRIMARY = ('F476', 'Pair65536', 'Pair524288')
EIGHT = 8
BARRIER = np.log2(15.)
SEED = 4901
eq = np.testing.assert_array_equal


def donate(early, open_after, bank_size):
    """Rotate permission, never the candidate, within the rejected stories."""
    assert not np.any(early & open_after)
    grants = np.zeros_like(early)
    for bank in np.arange(len(early)).reshape(-1, bank_size):
        refused = bank[~early[bank]]
        grants[refused] = np.roll(open_after[refused], len(refused)//2)
        assert grants[bank].sum() == open_after[bank].sum()
    return grants


def mixture(recent, passage, initial, second, reverse):
    """Score all in one order. Restore canonical row order before comparing."""
    order = slice(None, None, -1 if reverse else 1)
    a, b = recent[order], passage[order]
    base = read(a, b, initial[order])
    cost = base['Cost'][order].copy()
    weight = base['Weight'][order].copy()
    work = base['Positions'][order].copy()
    later = np.zeros_like(initial)
    if second is not None:
        assert not ((second > 0) & (initial > 0)).any()
        # A fresh start at nine has no posterior updates from the eight.
        new = read(a[:, EIGHT:], b[:, EIGHT:], second[order])
        use = second > 0
        cost[use, EIGHT:] = new['Cost'][order][use]
        weight[use, EIGHT:] = new['Weight'][order][use]
        work[initial == 0] += 103
        work[use] += 24
        later = second
    gain = (recent-cost).mean(1)
    assert np.isfinite(gain).all() and (-32*gain <= 2+1.e-10).all()
    return dict(Initial=initial, Second=later, Cost=cost, Weight=weight,
                Positions=work, Gain=gain)


def grants(lead, prefix_gain, cuts, bank_size):
    high = lead > cuts['cut']
    earned = ~high & (prefix_gain > BARRIER)
    rotate = donate(high, earned, bank_size)
    for name in POLICIES:
        eligible = lead > cuts['old'] if name in ('Soft','Silent') else high
        fallback = .0625 if name in ('Soft','Recalibrated') else 0.
        initial = np.where(eligible, .75, fallback)
        second = None
        if name == 'Late':
            second = .75*earned
        if name == 'Rotate':
            second = .75*rotate
        if name == 'LateSoft':
            second = .0625*(~high)
        yield name, initial, second


def summarize(stats, recent, right, refwork, bank_size):
    early = stats['Initial'] == .75
    second = stats['Second'] == .75
    saved = recent-stats['Cost']
    positions = stats['Positions']
    gain = stats['Gain']
    excess = np.maximum(0., -32*gain)
    def part(mask):
        return dict(n=int(mask.sum()), wrong=int((mask & ~right).sum()),
                    hurt=int((mask & (excess > 1e-10)).sum()),
                    right_saved=float((mask*right*gain).mean()),
                    wrong_saved=float((mask*~right*gain).mean()))
    return dict(gain=float(gain.mean()), high=int((early | second).sum()),
                first=float(saved[:, :EIGHT].sum(1).mean()/32),
                last=float(saved[:, EIGHT:].sum(1).mean()/32),
                early=part(early), late=part(second),
                held=int(((stats['Initial'] == 0) & (stats['Second'] == 0)).sum()),
                low_late=int((stats['Second'] == .0625).sum()),
                gross=float(excess.mean()/32), worst=float(excess.max()),
                harmed=int((excess > 1e-10).sum()), above_tenth=int((excess > .1).sum()),
                above_one=int((excess > 1.).sum()), positions=int(positions.sum()),
                extra=float(positions.sum()/refwork-1),
                by_bank=gain.reshape(-1, bank_size).mean(1).tolist())


def one(data, cuts, reverse, bank_size):
    recent, passage = data['recent'], data['candidate']
    # This is all the outcome information passed to the eight-token gate.
    evidence = (recent[:, :EIGHT]-passage[:, :EIGHT]).sum(1)
    options = grants(data['lead'], evidence, cuts, bank_size)
    stats = {p:mixture(recent, passage, before, later, reverse) for p,before,later in options}
    base = stats['Selective']
    for p in LATER:
        for k in ('Weight', 'Cost'):
            eq(base[k][:, :EIGHT], stats[p][k][:, :EIGHT])
            active = base['Initial'] > 0
            eq(base[k][active], stats[p][k][active])
    for p in ('Late', 'Rotate'):
        eq(stats[p]['Positions'].reshape(-1, bank_size).sum(1),
           stats['Late']['Positions'].reshape(-1, bank_size).sum(1))
    refwork = base['Positions'].sum()
    table = {p:summarize(res, recent, data['right'], refwork, bank_size)
             for p,res in stats.items()}
    return dict(n=len(evidence), right=int(data['right'].sum()), offer=int(data['offer'].sum()),
                rows=table), stats, evidence


def values(rows):
    yes, no = rows['Present'], rows['Missing']
    a, b = yes['Late']['Gain'], no['Late']['Gain']
    soft = yes['Soft']['Gain']
    return dict(soft=soft, saved=a, margin=a-.9*soft,
                incremental=a-yes['Selective']['Gain'], rotation=a-yes['Rotate']['Gain'],
                wait=yes['LateSoft']['Gain']-yes['Recalibrated']['Gain'],
                missing=b, missing_diff=b-no['Selective']['Gain'],
                permission=(no['Late']['Initial']+no['Late']['Second'] > 0).astype('f8'),
                harmed=(-32*b > 1.e-10).astype('f8'))


def interval(data, bank_size, repeats=5000):
    x = np.column_stack(list(data.values()))
    rng = np.random.default_rng(SEED)
    blocks = len(x)//bank_size
    assert repeats % 50 == 0
    draws = []
    for _ in range(repeats//50):
        idx = rng.integers(bank_size, size=(50, blocks, bank_size))
        idx += np.arange(blocks)[None, :, None]*bank_size
        draws.append(x[idx].mean((1,2)))
    endpoints = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
    ci = np.vstack([x.mean(0), endpoints]).T
    return dict(zip(data, ci.tolist(), strict=True))


def decide(ci, worst):
    def judge(point, evidence):
        return 'negative' if not point else 'success' if evidence else 'inconclusive'
    if ci['soft'][0] < .010 or ci['soft'][1] <= 0:
        transfer = 'inconclusive'
    else:
        limits = (worst <= 2+1e-10 and ci['margin'][0] >= 0 and ci['permission'][0] <= .03
                  and ci['harmed'][0] <= .03 and ci['missing'][0] >= -.002)
        clear = (ci['margin'][1] > 0 and ci['permission'][2] <= .03 and ci['harmed'][2] <= .03
                 and ci['missing'][1] >= -.002)
        transfer = judge(limits, clear)
    def helpful(j):
        return ci['incremental'][j] > 0 and ci['rotation'][j] > 0 and ci['missing_diff'][j] >= -.001
    return dict(transfer=transfer, helpful=judge(helpful(0), helpful(1)))


def study(inputs, cuts, reverse=False, bank_size=768, repeats=5000):
    report, rows, raw = {}, {}, {}
    for scope, data in inputs.items():
        report[scope], rows[scope], score = one(data, cuts, reverse, bank_size)
        raw[scope+'Evidence'] = score
        raw.update({scope+k:v for k,v in data.items()})
        for p, result in rows[scope].items():
            raw.update({scope+p+k:v for k,v in result.items()})
    ci = interval(values(rows), bank_size, repeats)
    bound = max(v['rows']['Late']['worst'] for v in report.values())
    return raw, dict(conditions=report, ci=ci, decision=decide(ci, bound))


def joint(answers):
    order = ['negative','inconclusive','success']
    return {k:min((answers[v]['decision'][k] for v in PRIMARY), key=order.index)
            for k in ('transfer','helpful')}
