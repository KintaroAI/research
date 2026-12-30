"""F422. Choose a shortlist using only saved keys. Reveal current keys or literal reads next."""
import numpy as np

import datecal_probe as prior

BUDGETS = (2, 8, 32, 128)
POLICIES = ('Raw', 'Standard', 'Balanced')
DATES = ('Old', 'Middle')
eq = np.testing.assert_array_equal


def take(values, indices):
    return np.take_along_axis(values, indices, axis=1)


def best(x, n):
    return np.argsort(-x, axis=1, kind='stable')[:, :n].astype('<u2')


def select(scores, tags):
    """Return ordered bank-local slots. No decoded text or current index here."""
    n = max(BUDGETS)
    top = best(scores, n)
    normalized = np.empty_like(scores)
    per_date = []
    for label in (~tags, tags):
        s = scores[:, label]
        spread = s.std(1, keepdims=True)
        assert (spread > 0).all()
        normalized[:, label] = (s-s.mean(1, keepdims=True))/spread
        per_date.append(np.flatnonzero(label).astype('<u2')[best(s, n//2)])
    shared = best(normalized, n)
    for size in BUDGETS:
        yield 'Raw'+str(size), top[:, :size]
        yield 'Standard'+str(size), shared[:, :size]
        # Tie by earlier bank slot, then merge in descending raw priority.
        slots = np.sort(np.concatenate([x[:, :size//2] for x in per_date], axis=1), axis=1)
        yield 'Balanced'+str(size), take(slots, best(take(scores, slots), size))


def literal(rows, quotes):
    """Offline all-open reference, storing a match bit per (quote, slot)."""
    owners = {}
    for i, row in enumerate(rows):
        for j in range(row.size-15):
            owners.setdefault(row[j:j+16].tobytes(), set()).add(i)
    hits = np.zeros((len(quotes), len(rows)), bool)
    for i, q in enumerate(quotes):
        hits[i, list(owners.get(q.tobytes(), []))] = True
    return hits


def reopen(slots, keys, matched):
    """Score only entries on the saved shortlist. The two readouts use different evidence."""
    key = take(keys, slots)
    text = take(matched, slots)
    nearest = np.min(np.where(key == key.max(1, keepdims=True), slots, 65535), 1)
    # argmax on an all-false row selects the highest-priority candidate.
    where = take(slots, text.argmax(1)[:, None])[:, 0]
    return nearest, where, text.sum(1, dtype='u1')


def references(ids, assignment, bank, raw):
    tags = prior.labels(assignment)
    interval = slice(bank*1024, (bank+1)*1024)
    contents = ids[interval]
    quote = contents.reshape(-1, 16)
    text = literal(contents, quote)
    reads = np.where(tags[:, None], raw['Pair']['middle'][interval], raw['Pair']['old'][interval])
    archived = literal(reads, quote)
    current = prior.scores(raw, 'Refresh', assignment, bank)
    return text, archived, current


def run(ids, raw, anchors, preflight):
    accumulated = {}
    for a in (0, 1):
        tag = prior.labels(a)
        assert tag.sum() == 512
        for b in (0, 1):
            # Finalize all choices before consulting the more expensive readouts.
            scores = prior.scores(raw, 'Raw', a, b)
            lists = dict(select(scores, tag))
            text, archived, current = references(ids, a, b, raw)
            f = dict(Raw=scores.argmax(1), Refresh=current.argmax(1), Text=text.argmax(1),
                     AllLiteral=archived.argmax(1), AllMatches=archived.sum(1),
                     Unique=text.sum(1) == 1)
            assert text.any(1).all()
            for name, key in [('Raw', 'Raw'), ('Refresh', 'Refresh'), ('Standard', 'Standard')]:
                row = lists['Standard2'][:, 0] if name == 'Standard' else f[name]
                eq(row, anchors[key][a, b*1024:(b+1)*1024].reshape(-1))
            for age, label in [('BestMiddle', tag), ('BestOld', ~tag)]:
                chosen = lists['Balanced2']
                win = chosen[label[chosen]]
                eq(win, anchors[age][a, b*1024:(b+1)*1024].reshape(-1))
            for k, slots in lists.items():
                if k.startswith('Balanced'):
                    assert (tag[slots].sum(1) == slots.shape[1]//2).all()
                assert np.all(np.diff(np.sort(slots.astype('i4'), axis=1), axis=1) > 0)
                if not preflight:
                    f[k] = slots
                    f[k+'Key'], f[k+'Literal'], f[k+'Matches'] = reopen(slots, current, archived)
            for k, arr in f.items():
                accumulated.setdefault(k, []).append(arr.astype('?' if k == 'Unique' else '<u2'))
    return {k: np.concatenate(v).reshape(2, 2048, 4, *v[0].shape[1:])
            for k, v in accumulated.items()}


def check_references(saved):
    target = np.arange(2048)[:, None] % 1024
    assert saved['Unique'][0].sum() == 8113
    eq(saved['Unique'][0], saved['Unique'][1])
    eq(saved['Text'][0], saved['Text'][1])
    first = saved['Text'][0]
    assert (first == target)[saved['Unique'][0]].all()
    cycled = int(((first+1) % 1024 == target).sum())
    assert cycled <= .01*8192
    old, middle = slice_dates(saved, 'Raw')
    old2, middle2 = slice_dates(saved, 'Refresh')
    wins = [int((x == target).sum()) for x in (old, middle, old2, middle2)]
    assert wins == [0, 3711, 3688, 3694]
    return dict(anchors=wins, unique=8113, cycled=cycled, text=int((first == target).sum()))


def slice_dates(saved, name):
    data = saved[name]
    level = np.arange(2048) % 2
    idx = np.arange(2048)
    return data[level, idx], data[1-level, idx]


def results(saved, ids, pair):
    target = np.arange(2048)[:, None] % 1024
    unique = saved['Unique'][0]
    views, choices, hits = {}, {}, {}
    for age, date in enumerate(DATES):
        assignment = (np.arange(len(target)) % 2 != age).astype(int)[:, None]
        readable = np.all(ids == pair[date.lower()], 1)

        def report(name, matches=None):
            index = slice_dates(saved, name)[age]
            hit = index == target
            good = hit if name == 'Text' else hit & readable[:, None]
            key = name+date
            views[key] = dict(top=int(hit.sum()), joint=int(good.sum()),
                              unique=int(hit[unique].sum()),
                              middleWins=int((index % 2 != assignment).sum()))
            if matches is not None:
                views[key].update(matched=int((matches > 0).sum()),
                                  multiple=int((matches > 1).sum()))
            hits[key] = hit.mean(1)

        for label in ['Raw', 'Refresh', 'Text']:
            report(label)
        report('AllLiteral', slice_dates(saved, 'AllMatches')[age])
        for policy in POLICIES:
            for n in BUDGETS:
                name = policy+str(n)
                candidates = slice_dates(saved, name)[age]
                included = (candidates == target[:, :, None]).any(2)
                choices[name+date] = dict(included=int(included.sum()),
                                          middle=int((candidates % 2 != assignment[:, :, None]).sum()))
                report(name+'Key')
                report(name+'Literal', slice_dates(saved, name+'Matches')[age])
    return views, choices, hits


def intervals(changes):
    a = np.column_stack(list(changes.values()))
    rng = np.random.default_rng(4221)
    blocks = []
    for _ in range(50):
        idx = rng.integers(1024, size=(100, 2, 1024), dtype='i4')
        idx[:, 1] += 1024
        flat = idx.reshape(100, 2048)+np.arange(100)[:, None]*2048
        weights = np.bincount(flat.ravel(), minlength=204800).reshape(100, 2048)
        blocks.append(weights @ a / 2048)
    bounds = np.percentile(np.vstack(blocks), [2.5, 97.5], axis=0)
    return {k: dict(mean=float(v.mean()), ci95=bounds[:, i].tolist())
            for i, (k, v) in enumerate(changes.items())}


def decide(recovery, low, delta, lower):
    if recovery < 0 or delta < -.05:
        return 'negative'
    return 'success' if low > 0 and lower > -.05 else 'inconclusive'


def summary(saved, ids, pair):
    views, choices, hits = results(saved, ids, pair)
    delta = {}
    for n in BUDGETS:
        for d in DATES:
            tag = 'Balanced'+str(n)+'Key'+d
            current = hits[tag]
            for base in ('Raw', 'Refresh', 'Raw'+str(n)+'Key', 'Standard'+str(n)+'Key',
                         'Balanced'+str(n)+'Literal'):
                delta[tag+'-'+base] = current-hits[base+d]
        delta['Recovery'+str(n)] = delta['Balanced'+str(n)+'KeyOld-Raw']-.8*(
            hits['RefreshOld']-hits['RawOld'])
    estimates = intervals(delta)
    x, y = estimates['Recovery8'], estimates['Balanced8KeyMiddle-Raw']
    verdict = decide(x['mean'], x['ci95'][0], y['mean'], y['ci95'][0])
    return dict(views=views, choices=choices, effects=estimates, decision=verdict)


def controls():
    ids = np.arange(6*64).reshape(6, 64)
    ids[5, 48:] = ids[0, 3:19]
    quotes = np.stack([ids[0, 3:19], ids[1, 12:28], np.arange(-16, 0)])
    matches = literal(ids, quotes)
    eq(np.argwhere(matches), [[0, 0], [0, 5], [1, 1]])
    candidates = np.array([[5, 0], [2, 1], [4, 0]], 'u2')
    s = np.ones(matches.shape)
    key, text, count = reopen(candidates, s, matches)
    eq(key, [0, 1, 0])
    eq(text, [5, 1, 4])
    eq(count, [2, 1, 0])
    s[:, 3] = 100
    matches[:, 3] = True
    for old, new in zip([key, text, count], reopen(candidates, s, matches), strict=True):
        eq(old, new)
    assert decide(0., .001, -.05, -.049) == 'success'
    assert decide(.1, 0., .1, .05) == 'inconclusive'
    assert decide(.1, .1, .1, -.05) == 'inconclusive'
    assert decide(-.01, -.02, 0., 0.) == 'negative'
    assert decide(.1, .1, -.051, -.1) == 'negative'
