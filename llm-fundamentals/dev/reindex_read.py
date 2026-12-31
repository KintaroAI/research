"""F457. Deduplicate full histories, fix winners using observations, then reveal future words."""
import numpy as np

from indirect_probe import bits
from reindex_panel import (ARMS, INDEX, SCOPES, H, N, M, calendar, candidates, routes, wrong)


eq = np.testing.assert_array_equal
STRIDE = 65536


def catalogue(a):
    all_rows = [a['source']]+[rows for arm in ARMS for rows in a[arm+'Read']]
    raw = np.concatenate(all_rows)
    assert raw.shape == (25*M, 64) and len(raw) < STRIDE
    vocab, ptr = np.unique(raw, axis=0, return_inverse=True)
    a['vocab'] = vocab
    a['records'] = ptr.astype('<u2').reshape(25, M)
    eq(vocab[a['records']].reshape(-1, 64), raw)


def labels(a, arm, idx, slots):
    """Complete passage identity, including every decoding error."""
    layer = 0 if idx == 'Literal' else (1+H*ARMS.index(arm)+calendar(a, idx, slots))
    payload = a['records'][layer, slots]
    questions = np.arange(N).reshape((1, N)+(1,)*(slots.ndim-2))
    return questions*STRIDE+payload


def direct(a, arm, loc):
    layer = 1+H*ARMS.index(arm)+np.arange(H)[:, None]
    return np.arange(N)*STRIDE+a['records'][layer, loc]


def find(codes, prices, idx):
    place = np.searchsorted(codes, idx)
    eq(codes[place], idx)
    return prices[place]


def ask(price, vocab, observations, codes, future=None):
    q = codes//STRIDE
    text = vocab[codes % STRIDE]
    if future is None:
        return price(text, observations[q])
    return price(np.hstack((text, observations[q])), future[q])


def cache(a, price, phase, batches, future=None):
    # Each record stores all 32 full-vocabulary log partition functions and target logits.
    codes = np.unique(np.concatenate([x.ravel() for x in batches]))
    obs = a['text'][:, 64:96]
    prices = np.vstack([ask(price, a['vocab'], obs, codes[j:j+8192], future)
                        for j in range(0, len(codes), 8192)])
    assert prices.shape == (len(codes), 32, 2) and np.isfinite(prices).all()
    sample = np.linspace(len(codes)-1, 0, 64, dtype='i8')
    eq(ask(price, a['vocab'], obs, codes[sample], future), prices[sample])
    eq(ask(price, a['vocab'], obs, codes[sample[:1]], future), prices[sample[:1]])
    a[phase+'Code'], a[phase+'Price'] = codes, prices
    work = dict(priced=len(codes), logical=sum(x.size for x in batches))
    print(phase, work, flush=True)
    return work


def choose(slots, price):
    assert price.shape == slots.shape+(32, 2) and slots.shape[-1] == 8
    cost = bits(price).sum(-1)
    rank = cost.argmin(-1)
    low = np.sort(cost, axis=-1)
    return np.take_along_axis(slots, rank[..., None], axis=-1)[..., 0], low[..., 1]-low[..., 0]


def cutoffs(cut, idx):
    return cut['Lexical' if idx in ('Lexical', 'Literal') else 'Learned']


def measure(a, price, cut):
    catalogue(a)
    batches = [labels(a, arm, idx, candidates(a, arm, scope, idx)) for arm, scope, idx in routes()]
    observed = cache(a, price, 'Observed', batches)
    assert observed['logical'] == len(ARMS)*len(SCOPES)*len(INDEX)*N*H*8
    next_steps = []
    for (arm, scope, idx), code in zip(routes(), batches):
        k = arm+scope+idx
        seen = find(a['ObservedCode'], a['ObservedPrice'], code)
        slot, gap = choose(candidates(a, arm, scope, idx), seen)
        a[k+'Slot'], a[k+'Gap'] = slot, gap
        a[k+'Keep'] = gap > cutoffs(cut, idx)
        next_steps.append(labels(a, arm, idx, slot))
    for arm in ARMS:
        for loc in [a['loc'], wrong(a['loc'])]:
            next_steps.append(direct(a, arm, loc))
    future = cache(a, price, 'Future', next_steps, a['text'][:, 96:])
    assert future['logical'] == len(ARMS)*(len(SCOPES)*len(INDEX)+2)*N*H
    return dict(observed=observed, future=future, recent=N)


def continuation(a, code):
    return bits(find(a['FutureCode'], a['FuturePrice'], code))


def qualification(price, old, seen, target):
    """Reorder old prices, exercise cache identity, then remove all later labels."""
    q = np.arange(32)
    slots = old['PresentLexicalList'][:32]
    slots = np.vstack((slots, slots[::-1]))
    ids = np.r_[q, q[::-1]]
    fake = dict(text=old['text'], vocab=old['archive'])
    indices = ids[:, None]*STRIDE+slots
    stats = cache(fake, price, 'Observed', [indices])
    assert stats == dict(logical=512, priced=256)
    observed = find(fake['ObservedCode'], fake['ObservedPrice'], indices)
    eq(observed, old['PresentLexicalPrice'][ids])
    winners, gap = choose(slots, observed)
    eq(winners, old['PresentLexicalChoice'][ids])
    eq(gap, old['PresentLexicalMargin'][ids])
    loc = winners+ids*STRIDE
    cache(fake, price, 'Future', [loc], target)
    eq(find(fake['FutureCode'], fake['FuturePrice'], loc), old['PresentLexicalFuture'][ids])
    damaged = old['text'].copy()
    damaged[:, 96:] = (target+331) % 10000
    fake['text'] = damaged
    eq(damaged[:, 64:96], seen)
    cache(fake, price, 'Observed', [indices])
    eq(observed, find(fake['ObservedCode'], fake['ObservedPrice'], indices))
    slot, gap = choose(slots, np.zeros_like(observed))
    eq(slot, slots[:, 0])
    eq(gap, 0.)
