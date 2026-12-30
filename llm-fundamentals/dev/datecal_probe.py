"""F419. Rank stored rows with the help of a single bit of version metadata."""
import numpy as np

DATES = ('Old', 'Middle')
INVARIANT = ('Raw', 'Center', 'Standard', 'Margin')
eq = np.testing.assert_array_equal


def unit(x):
    x = x.astype('f8')
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    assert np.isfinite(norm).all() and norm.min() > 1e-8
    return x/norm


def labels(assignment):
    assert assignment in (0, 1)
    return np.arange(1024) % 2 != assignment


def placebo():
    return np.arange(1024) // 2 % 2 == 1


def group_stats(scores, tags):
    """No target, query index or true writing date enters the score adjustment."""
    best, centered, normal, margin = [], [], [], []
    for group in (~tags, tags):
        slots = np.flatnonzero(group)
        x = scores[:, slots]
        assert len(slots)*2 == len(tags)
        spread = x.std(1)
        assert (spread > 0).all()
        leader = x.argmax(1)
        top = x[np.arange(len(x)), leader]
        edge = top-x.mean(1)
        best.append(slots[leader])
        centered.append(edge)
        normal.append(edge/spread)
        second = np.partition(x, -2, axis=1)[:, -2]
        margin.append((top-second)/spread)
    return np.stack(best), np.stack(centered), np.stack(normal), np.stack(margin)


def choose(best, score):
    """Keep the earlier bank slot on a cross-date tie."""
    right = (score[0] < score[1]) | ((score[0] == score[1]) & (best[1] < best[0]))
    return np.where(right, best[1], best[0])


def adjust(s, dates, damaged):
    best, center, normal, margin = group_stats(s, dates)
    alt, _, wrong, _ = group_stats(s, damaged)
    return dict(Center=choose(best, center), Standard=choose(best, normal),
                Margin=choose(best, margin), Wrong=choose(alt, wrong),
                BestOld=best[0], BestMiddle=best[1])


def scores(raw, mode, assignment, bank):
    take = slice(bank*1024, (bank+1)*1024)
    quotes = unit(raw['Pair']['query'].reshape(2048, 4, 128)[take].reshape(4096, 128))
    if mode == 'Raw':
        pair = [raw[k]['query'] for k in ('Split', 'Practice')]
    else:
        assert mode == 'Refresh'
        pair = [raw['Pair']['refresh'+d] for d in DATES]
    old, mid = [x.reshape(2048, 4, 128)[take].mean(1, dtype='f8') for x in pair]
    keys = unit(np.where(labels(assignment)[:, None], mid, old))
    result = quotes @ keys.T
    assert result.shape == (4096, 1024) and np.isfinite(result).all()
    return result


def winners(raw, preflight):
    rows = {}
    for assignment in (0, 1):
        tags = labels(assignment)
        fake = placebo()
        for bank in (0, 1):
            x = scores(raw, 'Raw', assignment, bank)
            win = dict(Raw=x.argmax(1))
            if preflight:
                for part in (tags, fake):
                    assert part.sum() == 512 and (part & tags).sum() == (512 if part is tags else 256)
                    for group in (part, ~part):
                        assert (x[:, group].std(1) > 0).all()
            else:
                win.update(adjust(x, tags, fake))
            win['Refresh'] = scores(raw, 'Refresh', assignment, bank).argmax(1)
            for name, v in win.items():
                rows.setdefault(name, []).append(v.astype('<u2'))
    return {k: np.stack(v).reshape(2, 2048, 4) for k, v in rows.items()}


def count(rows, middle, exact):
    target = np.arange(len(rows))[:, None] % 1024
    hits = rows == target
    joint = hits & exact[:, None]
    view = dict(top=int(hits.sum()), joint=int(joint.sum()), middleWins=int(middle.sum()),
                banks=hits.reshape(2, -1).sum(1).tolist(), positions=hits.sum(0).tolist())
    return view, hits, joint


def evaluate(rows, pair, ids):
    result, hits, joint = {}, {}, {}
    middle = np.stack([labels(i) for i in (0, 1)])
    for g, date in enumerate(DATES):
        # Target-specific selection is evaluation only. Each target has both dates.
        selected = np.arange(2048) % 2 != g
        exact = np.all(pair[date.lower()] == ids, 1)
        for name, raw in rows.items():
            if name.startswith('Best') and name != 'Best'+date:
                continue
            key = ('Known' if name.startswith('Best') else name)+date
            idx = np.where(selected[:, None], raw[1], raw[0])
            winner = middle[selected.astype(int)[:, None], idx]
            result[key], hits[key], joint[key] = count(idx, winner, exact)
        if 'Known'+date in hits:
            assert result['Known'+date]['middleWins'] == 8192*g
            for mode in INVARIANT:
                assert not (hits[mode+date] & ~hits['Known'+date]).any()
    return result, hits, joint


def estimates(arrays):
    x = np.column_stack(list(arrays.values()))
    random = np.random.default_rng(4191)
    blocks = []
    for _ in range(50):
        a = random.integers(1024, size=(100, 2, 1024), dtype='i4')
        a[:, 1] += 1024
        b = a.reshape(100, -1)+np.arange(100)[:, None]*2048
        weights = np.bincount(b.ravel(), minlength=204800).reshape(100, 2048)
        blocks.append((weights @ x)/2048)
    q = np.percentile(np.vstack(blocks), [2.5, 97.5], axis=0)
    return {k: dict(mean=float(a.mean()), ci95=q[:, i].tolist()) for i, (k, a) in enumerate(arrays.items())}


def verdict(capacity, point, lower):
    if capacity < .05:
        return 'inconclusive'
    if point[0] < .05 or point[1] < -.05 or min(point[2:]) <= 0:
        return 'negative'
    if lower[1] <= -.05 or min(lower[0], *lower[2:]) <= 0:
        return 'inconclusive'
    return 'success'


def summary(rows, pair, ids):
    views, result, joint = evaluate(rows, pair, ids)
    changes = {}
    for mode in ('Center', 'Standard', 'Wrong', 'Margin', 'Refresh', 'Known'):
        for date in DATES:
            tag = mode+date
            changes[tag] = result[tag].mean(1)-result['Raw'+date].mean(1)
        changes[mode+'Equal'] = (changes[mode+'Old']+changes[mode+'Middle'])/2
    for date in DATES:
        a = 'Standard'+date
        for alternative in ('Wrong', 'Center', 'Margin', 'Refresh'):
            changes[a+'-'+alternative] = result[a].mean(1)-result[alternative+date].mean(1)
        changes[a+'Joint'] = joint[a].mean(1)-joint['Raw'+date].mean(1)
    effects = estimates(changes)
    tests = ['StandardOld', 'StandardMiddle', 'StandardEqual', 'StandardOld-Wrong']
    status = verdict(effects['KnownOld']['mean'], [effects[k]['mean'] for k in tests],
                     [effects[k]['ci95'][0] for k in tests])
    return dict(views=views, effects=effects, decision=status)


def controls():
    for i in (0, 1):
        tags = labels(i)
        assert tags.sum() == 512 and (tags & placebo()).sum() == 256
    x = np.array([[9., 105., 1., 104., 2., 100., 3., 101.],
                  [0., 10., 2., 12., 3., 13., 1., 11.]])
    tags = np.arange(8) % 2 == 1
    fake = np.arange(8)//2 % 2 == 1
    original = adjust(x, tags, fake)
    eq(original['Center'], [0, 4])
    eq(original['Standard'], [0, 4])
    eq(original['Margin'], [0, 4])
    eq(original['Wrong'], [1, 5])
    eq(original['BestMiddle'], [1, 5])
    eq(original['BestOld'], [0, 4])
    altered = x.copy()
    altered[:, tags] = altered[:, tags]*2+7
    eq(adjust(altered, tags, fake)['Standard'], [0, 4])
    eq(adjust(altered, tags, fake)['Center'], [0, 5])
    eq(adjust(x[:, ::-1], ~tags, fake)['Standard'][1], 2)
    rows = np.repeat(np.arange(2048)[:, None] % 1024, 4, 1)
    v, _, _ = count(rows, rows % 2 == 1, np.arange(2048) % 2 == 0)
    assert v['top'] == 8192 and v['joint'] == v['middleWins'] == 4096
    point = [.06, -.03, .015, .06]
    low = [.04, -.04, .002, .04]
    assert verdict(.1, point, low) == 'success'
    assert verdict(.04, point, low) == 'inconclusive'
    for i, v in enumerate([.049, -.051, 0., 0.]):
        a = point.copy()
        a[i] = v
        assert verdict(.1, a, low) == 'negative'
        b = low.copy()
        b[i] = -.05 if i == 1 else 0.
        assert verdict(.1, point, b) == 'inconclusive'
