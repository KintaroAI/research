"""F531. Run the full reader, pricing each visible prefix once or in separate blocks."""
from time import perf_counter

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import finalist_policy
import offset_model
import recsa_assignment_rules as assignment
import recsa_utility_model as utility
from recsa_utility_data import cost
from timefold_index import combine

NAMES = ('Recent', 'First', 'Legacy', 'Soft', 'Two', 'Three', 'Linear', 'Single')
PRICED = NAMES[2:-1]
WORK = dict(Recent=127, First=255, Legacy=1302, Soft=1112, Two=1112, Three=1367, Linear=1367, Single=795)


def pad(x, batch):
    return x if len(x) % batch == 0 else x[np.arange(len(x)+(-len(x))%batch)%len(x)]


def encode(writer, words):
    rows = torch.as_tensor(np.ascontiguousarray(pad(words, 512), dtype='i8'), device='cuda')
    return offset_model.encode(writer, rows)[:len(words)]


def store(index, writer, words):
    a = encode(writer, words[:, :64])
    b = encode(writer, words[:, 64:])
    keys = combine(b, a)
    for w, k in zip(words, keys, strict=True):
        index.append(w, k)


def search(index, writer, q):
    v = encode(writer, q)
    _, _, ids = index.search(v)
    return v, ids


def cosine(keys, v):
    k = keys.astype('f8')
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    q = v.astype('f8')
    return (k*q[:, None]).sum(2) / np.linalg.norm(q, axis=1)[:, None]


@torch.no_grad()
def price(lm, seq, count, legacy, share=False):
    """Issue all costs for the final count IDs. No hidden gap or future available."""
    assert len(seq)%32 == 0 and count in (64, 96)
    start = seq.shape[1]-count
    if legacy:
        return np.column_stack([cost(lm, seq[:, :i], seq[:, i:i+32])
                                for i in range(start, seq.shape[1], 32)])
    rows = torch.as_tensor(seq, dtype=torch.long, device='cuda')
    result = []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        for part in rows.split(32):
            states = lm.hidden(lm.table(part[:, :-1]))
            values = []
            for i in range(start, seq.shape[1], 32):
                if share and i == 96:
                    continue
                # The same output tile as Legacy. The hidden prefix is shared.
                logits = lm.read(states[:, i-1:i+31])
                logp = logits.double().log_softmax(-1).gather(-1, part[:, i:i+32, None])
                values.append(-logp[..., 0]/np.log(2.))
            result.append(torch.cat(values, 1))
    z = torch.cat(result).cpu().numpy()
    if not share:
        return z
    assert count == 96 and start == 64
    # Length 127 changes projection rounding. Preserve that exact operation.
    middle = cost(lm, seq[:, :96], seq[:, 96:128])
    return np.column_stack((z[:, :32], middle, z[:, 32:]))


def visible(lm, records, q, policy='Soft'):
    n = len(q)
    full = np.column_stack((records[:, :, -64:].reshape(-1, 64), np.repeat(q, 2, axis=0)))
    exact = policy not in ('Legacy', 'Single')
    obs = price(lm, pad(full, 32), 96, policy == 'Legacy', exact)[:n*2].reshape(n, 2, 96)
    ref = price(lm, pad(q, 32), 64, policy != 'Single')[:n]
    return obs, ref


def priors(models, observed, reference, keys, v, names=PRICED):
    mean, scale, rule, attention, linear = models
    out = {}
    if set(names) & {'Legacy', 'Soft', 'Single'}:
        rank, features = finalist_policy.signals(observed, reference)
        _, high = finalist_policy.apply('Two', np.asfortranarray(features), rule)
        old = np.where(high, .75, .0625)
        w = np.zeros((len(rank), 3))
        w[:, 0], w[np.arange(len(rank)), rank+1] = 1-old, old
        for k in names:
            if k in ('Legacy', 'Soft', 'Single'):
                out[k] = w
    if set(names) & {'Two', 'Three', 'Linear'}:
        raw = utility.features(observed, reference, cosine(keys, v))
        x = torch.from_numpy(np.clip((raw-mean)/scale, -8., 8.))
        if 'Three' in names or 'Two' in names:
            w = utility.predict(attention, x)
            if 'Three' in names:
                out['Three'] = w
            if 'Two' in names:
                out['Two'] = assignment.collapse(w)
        if 'Linear' in names:
            out['Linear'] = utility.predict(linear, x)
    return out


def future(lm, q, y, records=None):
    """Only after choosing a record. Score the next 32 words causally."""
    past = q if records is None else np.column_stack((records, q))
    return cost(lm, pad(past, 32), pad(y, 32))[:len(q)]


def read(lm, q, y, records, name=None, w=None):
    values = np.empty((len(q), 3, 32))
    values[:, 0] = future(lm, q, y)
    if name in ('Legacy', 'Soft', 'Two', 'Single'):
        win = records[np.arange(len(q)), w[:, 1:].argmax(1)]
        values[:, 1] = future(lm, q, y, win)
        # Only the winning column is active. Both slots use the same single read.
        values[:, 2] = values[:, 1]
    else:
        for j in range(2):
            values[:, j+1] = future(lm, q, y, records[:, j])
    return values


def pipeline(models, index, name, q, y):
    """Deploy just one policy for timing, from query to issued costs."""
    lm, writer, scorers = models
    if name == 'Recent':
        return future(lm, q, y), (0., 0., 0.)
    t0 = perf_counter()
    v, ids = search(index, writer, q)
    t1 = perf_counter()
    if name == 'First':
        return future(lm, q, y, index.text[ids[:, 0]]), (t1-t0, 0., 0.)
    records = index.text[ids]
    obs, ref = visible(lm, records, q, name)
    t2 = perf_counter()
    w = priors(scorers, obs, ref, index.key[ids], v, [name])[name]
    t3 = perf_counter()
    forecasts = read(lm, q, y, records, name, w)
    return utility.issued(w, forecasts), (t1-t0, t2-t1, t3-t2)
