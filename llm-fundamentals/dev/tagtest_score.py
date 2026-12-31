"""F476. Transfer the two fixed address budgets to four new banks."""
import numpy as np

import tag_index as tags
import reindex_read as price
from reindex_score import deltas
from indirect_probe import bits
from backoff_probe import read
from reindex_panel import SCOPES, wrong
from tagtest_data import N, Q, B


METHODS = ('All', 'Rare8', 'Rare16')
eq = np.testing.assert_array_equal


def rank(a, method, scope):
    # Reuse F471 directly on each disjoint pair of banks.
    choices = []
    for j in range(2):
        records = a[method+'Tags'][2*B*j:2*B*(j+1)]
        obs = a['text'][2*Q*j:2*Q*(j+1), 64:96]
        choices.append(tags.rank(records, obs, a['letters'], a['df'], scope == 'Missing')+2*B*j)
    slots = a[scope+method+'List'] = np.vstack(choices)
    assert slots.shape == (N, 8)
    eq(slots//B, np.broadcast_to(((np.arange(N)//Q) ^ int(scope == 'Missing'))[:, None], slots.shape))
    assert (np.diff(np.sort(slots.astype(int), axis=1), axis=1) > 0).all()


def qualify(a, reader):
    addresses = tags.addresses(a['source'], a['letters'], a['df'], True)
    for method in METHODS:
        a[method+'Tags'] = addresses[method]
    rank(a, 'All', 'Present')
    rank(a, 'All', 'Missing')
    loc = a['loc']
    off = wrong(loc)
    seen, target = a['text'][:, 64:96], a['text'][:, 96:]
    a['Recent'] = reader(seen, target)
    for field, pos in [('Direct', loc), ('Wrong', off)]:
        a[field] = reader(np.hstack((a['archive'][pos], seen)), target)
    out = []
    good = np.all(a['source'] == a['archive'], axis=-1)
    for bank in range(4):
        query = np.arange(bank*Q, (bank+1)*Q)
        correct = loc[query]
        eligible = good[correct]
        dates = [int(eligible[g::6].sum()) for g in range(6)]
        full = int(good[bank*B:bank*B+B].sum())
        ranked = a['PresentAllList'][query]
        out.append(dict(full=full, eligible=int(eligible.sum()), dates=dates,
                        offered=int((ranked == correct[:, None]).sum()),
                        displaced=int((ranked == off[query, None]).sum()),
                        recent=float(bits(a['Recent'][query]).mean()),
                        direct=float(bits(a['Direct'][query]).mean()),
                        wrong=float(bits(a['Wrong'][query]).mean())))
    return out


def gates(rows):
    read_bad = search_bad = utility_bad = 0
    for row in rows:
        read_bad += int(row['full']/B < .85 or row['eligible']/Q < .85 or min(row['dates'])/128 < .80)
        search_bad += int(row['offered']/Q <= .40 or row['displaced']/Q >= .05)
        utility_bad += int(row['recent']-row['direct'] < .10 or row['wrong']-row['direct'] < .20)
    return read_bad, search_bad, utility_bad


def evaluate(a, reader, cutoff):
    groups = [scope+method for scope in SCOPES for method in METHODS]
    vocab, ids = np.unique(a['archive'], axis=0, return_inverse=True)
    a['vocab'], a['payload'] = vocab, ids.reshape(-1).astype('<u2')
    eq(a['vocab'][a['payload']], a['archive'])
    candidates = [np.arange(N)[:, None]*price.STRIDE+a['payload'][a[k+'List']] for k in groups]
    observed = price.cache(a, reader, 'Observed', candidates)
    codes = []
    for key, labels in zip(groups, candidates, strict=True):
        values = price.find(a['ObservedCode'], a['ObservedPrice'], labels)
        slot, gap = price.choose(a[key+'List'], values)
        a[key+'Slot'], a[key+'Margin'], a[key+'Keep'] = slot, gap, gap > cutoff
        codes.append(np.arange(N)*price.STRIDE+a['payload'][slot])
    future = price.cache(a, reader, 'Future', codes, a['text'][:, 96:])
    recent = bits(a['Recent'])
    loc = a['loc']
    report = {}
    for k, labels in zip(groups, codes, strict=True):
        candidate = price.continuation(a, labels)
        high = a[k+'Keep']
        costs, _, pos = read(recent, candidate, high, 'Soft')
        assert (pos == 950).all()
        gain = a[k+'Gain'] = (recent-costs).mean(1)
        chosen = a[k+'Slot'] == loc
        exact = chosen & (a['archive'][a[k+'Slot']] == a['source'][loc]).all(1)
        offer = a[k+'Offer'] = np.any(a[k+'List'] == loc[:, None], axis=1)
        assert (chosen <= offer).all()
        def entry(idx):
            n = int(idx.sum())
            if not n:
                return dict(n=0)
            return dict(n=n, **deltas(gain[idx]), offered=int(offer[idx].sum()),
                        selected=int(chosen[idx].sum()), exact=int(exact[idx].sum()),
                        accepted=int(high[idx].sum()), wrong_high=int((high & ~chosen & idx).sum()))
        report[k] = dict(all=entry(np.ones(N, bool)), high=entry(high), low=entry(~high),
                         banks=[entry(loc//B == i) for i in range(4)])
    assert observed['logical'] == 8*future['logical'] == N*6*8
    return report, dict(observed=observed, future=future, positions=N*6*950)


def differences(a):
    x = {}
    for field in ('Offer', 'Gain'):
        x[field] = a['PresentRare8'+field].astype('f8')-a['PresentRare16'+field]
    for kind in METHODS:
        x[kind+'Missing'] = a['Missing'+kind+'Gain']
        x[kind+'High'] = a['Missing'+kind+'Keep'].astype('f8')
        x[kind+'Use'] = a['Present'+kind+'Gain']
    x['Extra'] = x['Rare8High']-x['Rare16High']
    return x


def intervals(data):
    x = np.column_stack(list(data.values()))
    rng = np.random.default_rng(4763)
    run = []
    for _ in range(100):
        draw = rng.integers(Q, size=(50, 4, Q), dtype='i4')+Q*np.arange(4)[None, :, None]
        row = draw.reshape(50, N)+np.arange(50)[:, None]*N
        count = np.bincount(row.ravel(), minlength=N*50).reshape(50, N)
        run.append(count@x/N)
    ci = np.percentile(np.vstack(run), [2.5, 97.5], axis=0)
    return {k: dict(mean=float(v.mean()), bounds=ci[:, j].tolist()) for j, (k, v) in enumerate(data.items())}


def outcome(ci):
    def pass_check(point):
        def measure(k, upper=False):
            return ci[k]['mean'] if point else ci[k]['bounds'][int(upper)]
        benefit = measure('Offer') > 0 and measure('Gain') > 0
        risk = (measure('Rare8High', True) <= .05 and measure('Extra', True) <= .01
                and measure('Rare8Missing') >= -.005)
        return benefit, risk
    return {k: 'negative' if not p else 'success' if c else 'inconclusive'
            for k, p, c in zip(['benefit', 'risk'], pass_check(True), pass_check(False), strict=True)}


def controls():
    tags.controls()
    check = {k: dict(mean=value, bounds=[value, value]) for k, value in [
        ('Offer', .01), ('Gain', .01), ('Rare8High', .05), ('Extra', .01), ('Rare8Missing', -.005)]}
    assert outcome(check) == dict(benefit='success', risk='success')
    for key in check:
        idx = int(key in ('Rare8High', 'Extra'))
        decision = 'benefit' if key in ('Offer', 'Gain') else 'risk'
        saved = check[key]
        fail = saved['mean']+(.01 if idx else -.01)
        check[key] = dict(mean=saved['mean'], bounds=saved['bounds'].copy())
        check[key]['bounds'][idx] = fail
        assert outcome(check)[decision] == 'inconclusive'
        check[key]['mean'] = fail
        assert outcome(check)[decision] == 'negative'
        check[key] = saved
    x = np.arange(N)/N
    ci = intervals(dict(a=x, b=-x))
    np.testing.assert_allclose(ci['a']['bounds'], -np.array(ci['b']['bounds'])[::-1])
    eq(wrong(np.array([1023, 2047, 3071, 4095])), [0, 1024, 2048, 3072])
