"""F537. Permissions from a prompt, then from two unpriced records."""
import numpy as np

NAMES = ('Recent', 'Always', 'Before', 'After', 'Cascade', 'Address', 'Cosine', 'Fast', 'AllFast')
SELECT = ('Before', 'After', 'Cascade', 'Address', 'Cosine')
LEVELS = (25, 50, 75)
PENALTY = .01


def distinct(q):
    """Mark the first occurrence of each subword in a row."""
    rank = np.argsort(q, axis=1, kind='stable')
    values = np.take_along_axis(q, rank, 1)
    first = np.ones(q.shape, bool)
    first[:, 1:] = values[:, 1:] != values[:, :-1]
    mask = np.empty_like(first)
    np.put_along_axis(mask, rank, first, 1)
    return mask


def prompt(q, tables):
    """No bank, search or language model runs before these summaries."""
    prior, letters = tables
    seen = distinct(q)
    p = prior[q]*letters[q]
    u = p*seen
    values = [seen.mean(1), letters[q].mean(1), p.mean(1), p.std(1), (p*p).mean(1),
              u.sum(1), (u*u).sum(1), u.max(1), (u >= 4.).sum(1), (u >= 6.).sum(1),
              (p-u).max(1), (p-u).sum(1), (p[:, 1:]*p[:, :-1]).max(1)]
    for a in (slice(0,32),slice(32,64),slice(64,None)):
        values += [p[:, a].max(1), p[:, a].mean(1), u[:, a].sum(1), (p[:, a]-u[:, a]).sum(1)]
    return np.column_stack(values)


def overlap(q, records, tables):
    """Distinct shared subwords and ordered pairs, with rarity and position."""
    prior, letters = tables
    p = prior[q]*letters[q]
    u = p*distinct(q)
    m = q[:, None, :, None] == records[:, :, None, :]
    hits = m.any(3)
    weight = u[:, None, :]*hits
    total = p[:, None, :]*hits
    bigram = (m[:, :, :-1, :-1] & m[:, :, 1:, 1:]).any(3)
    pair = bigram*(p[:, :-1]*p[:, 1:])[:, None, :]
    items = [(weight > 0).sum(2), weight.sum(2), weight.max(2), (weight*weight).sum(2),
             (weight >= 4.).sum(2), (weight >= 6.).sum(2),
             (total-weight).sum(2), (total-weight).max(2),
             (pair > 0).sum(2), pair.max(2), pair.sum(2),
             weight.sum(2)/np.maximum(1., u.sum(1)[:, None])]
    for a in (slice(0,32), slice(64,None)):
        items += [total[:, :, a].max(2), total[:, :, a].sum(2)]
    return np.stack(items, -1)


def evidence(q, before, records, cosine, tables):
    raw = np.vstack([overlap(q[i:i+64], records[i:i+64], tables) for i in range(0,len(q),64)])
    both = np.concatenate((cosine[..., None], raw), axis=2)
    return np.column_stack((before, both.max(1), np.abs(both[:, 0]-both[:, 1])))


def fit(x, positive, negative):
    """Regularized weighted logistic regression with a damped Newton step."""
    total = (positive+negative).sum()
    pos, all_weight = positive/total, (positive+negative)/total
    mean = x.mean(0)
    sd = x.std(0)
    sd[sd < 1.e-10] = 1.
    design = np.column_stack((np.ones(len(x)), (x-mean)/sd))
    penalty = np.r_[0., np.full(x.shape[1], PENALTY)]
    b = np.zeros(len(penalty))
    b[0] = np.log(positive.sum()/negative.sum())

    def loss(beta):
        z = design @ beta
        return all_weight @ np.logaddexp(z, 0.) - pos @ z + .5*np.sum(penalty*beta**2)

    trace = []
    for _ in range(64):
        z = design @ b
        p = np.exp(-np.logaddexp(-z,0.))
        gradient = design.T @ (all_weight*p-pos)+penalty*b
        norm = np.linalg.norm(gradient, np.inf)
        value = loss(b)
        trace.append((value, norm))
        if norm < 1.e-10:
            break
        curvature = (design.T*(all_weight*p*(1-p))) @ design + np.diag(penalty)
        direction = np.linalg.solve(curvature, gradient)
        scale = 1.
        while loss(b-scale*direction) > value-1.e-4*scale*(gradient@direction)+1.e-14:
            scale *= .5
            assert scale > 1.e-12
        b -= scale*direction
    assert norm < 1.e-10 and np.isfinite(b).all()
    return dict(b=b, mean=mean, sd=sd, trace=np.asarray(trace))


def evaluate(model, x):
    return model['b'][0]+(((x-model['mean'])/model['sd'])*model['b'][1:]).sum(1)


def train(before, after, similarity, gain, hit):
    pos = np.maximum(gain,0.)
    neg = np.maximum(-gain,0.)+.25
    rules = dict(Before=fit(before,pos,neg), After=fit(after,pos,neg),
                 Address=fit(after, hit.astype('f8'), (~hit).astype('f8')))
    scores = dict(Before=evaluate(rules['Before'], before), Cosine=similarity.max(1))
    for name in ('After', 'Address'):
        scores[name] = evaluate(rules[name], after)
    rules['Cosine'] = {}
    for k, val in scores.items():
        rules[k]['cuts'] = np.percentile(val, [100-i for i in LEVELS])
    front = float(np.percentile(scores['Before'], 15))
    reach = scores['Before'] > front
    q = 1-np.asarray(LEVELS)/100./reach.mean()
    assert np.all(q > 0)
    rules['Cascade'] = dict(front=np.array(front), cuts=np.quantile(scores['After'][reach], q))
    return rules


def front(name, q, rules, tables, idx=1):
    all_rows = np.ones(len(q), bool)
    if name == 'Recent':
        return ~all_rows, None
    qx = prompt(q, tables) if name in ('Before','Cascade','After','Address','Fast') else None
    if name in ('Before','Cascade'):
        z = evaluate(rules['Before'], qx)
        cutoff = rules['Before']['cuts'][idx] if name == 'Before' else rules['Cascade']['front']
        return z > cutoff, qx
    return all_rows, qx


def back(name, q, before, records, cosine, rules, tables, idx=1):
    if name in ('Before','Always','AllFast'):
        return np.ones(len(q), bool)
    if name == 'Cosine':
        return cosine.max(1) > rules[name]['cuts'][idx]
    features = evidence(q, before, records, cosine, tables)
    head = 'Address' if name == 'Address' else 'After'
    cutoff = 'After' if name == 'Fast' else name
    return evaluate(rules[head], features) > rules[cutoff]['cuts'][idx]


def key(name, level):
    return name if level == 50 else name+str(level)


def all_routes(q, records, similarity, tables, rules):
    """Reference replay. Only the timed path pays for just the rows it visits."""
    before = prompt(q, tables)
    after = evidence(q, before, records, similarity, tables)
    pre = evaluate(rules['Before'], before)
    scores = dict(Before=pre, After=evaluate(rules['After'], after),
                  Address=evaluate(rules['Address'], after), Cosine=similarity.max(1))
    scores['Cascade'] = scores['After']
    yes = np.ones(len(q), bool)
    search = dict(Recent=~yes, Always=yes, AllFast=yes)
    accept = dict(search)
    for i, level in enumerate(LEVELS):
        for name in SELECT:
            k = key(name, level)
            ok = scores[name] > rules[name]['cuts'][i]
            search[k] = ok if name == 'Before' else pre > rules['Cascade']['front'] if name == 'Cascade' else yes
            accept[k] = search[k] & ok
    search['Fast'], accept['Fast'] = search['After'], accept['After']
    return search, accept, dict(before=before, after=after)
