"""F00046 non-training checks separate from the exact replay in endings_in_context."""
from collections import Counter
import json
import math

import numpy as np
import torch

import matched_text as text


def code(chars):
    value = 0
    for c in chars:
        value = 27 * value + (c - 96 if c != 32 else 0)
    return value


def validate_gate(d, first, name):
    # Use a direct probability recursion, independent of filter_prior and mix_loss.
    left = np.exp2(-d[first])
    right = np.exp2(-d['G4'])
    w = .5
    prior = []
    loss = []
    for p, q in zip(left.tolist(), right.tolist()):
        prior.append(w)
        prob = (1. - w) * p + w * q
        loss.append(-math.log2(prob))
        w = (255 * w * q + (1. - w) * p) / (256 * prob)
    np.testing.assert_allclose(prior, d[name + '_prior'], atol=1e-10, rtol=0)
    np.testing.assert_allclose(loss, d[name], atol=1e-10, rtol=0)


@torch.inference_mode()
def neural_error(weights, routes, raw, bits):
    # Independently materialize the one-hot vectors and multiply in float64.
    val = torch.tensor([c-96 if c != 32 else 0 for c in raw])
    x = val.unfold(0, 8, 1)[:-1]
    y = val[8:]
    outputs = []
    for start in range(0, len(y), 512):
        part = slice(start, start+512)
        chosen = weights[routes[part]].double()
        onehot = torch.nn.functional.one_hot(x[part], 27).double().view(-1, 216, 1)
        h = torch.bmm(chosen[:, :3456].reshape(-1, 16, 216), onehot).squeeze(-1)
        h = h + chosen[:, 3456:3472]
        h = h * .5 * (1 + torch.erf(h / math.sqrt(2)))
        logits = torch.bmm(chosen[:, 3472:3904].reshape(-1, 27, 16), h.unsqueeze(2))
        prob = torch.softmax(logits.squeeze(2) + chosen[:, 3904:], dim=1)
        outputs.append(-torch.log2(prob.gather(1, y[part, None])).flatten())
    error = float(np.max(np.abs(torch.cat(outputs).numpy()-bits)))
    assert error < 3e-5
    return error


class Audit:
    def __init__(self, train_g, probes, table, nets):
        train, raw_probes, _ = text.corpora()
        assert raw_probes == probes and len(train_g) == len(train['G'])-8
        self.nets = nets
        self.table = table
        self.shuffled = [text.permuted(k, probes[k]) for k in 'SG']
        self.totals, self.answers = Counter(), Counter()
        for k in 'SG':
            b = train[k]
            self.totals.update(b[t-4:t] for t in range(8, len(b)))
            self.answers.update(b[t-4:t+1] for t in range(8, len(b)))
        g = train['G']
        self.ending = {g[i-4:i] for i in range(8, len(g))}
        self.active = {table[code(x)] for x in self.ending}
        self.eight = {g[i-8:i] for i in range(8, len(g))}
        self.nine = {g[i-8:i+1] for i in range(8, len(g))}
        self.result = {}

    def check(self, d, key):
        raw = d['raw'].tobytes()
        assert len(raw) == 131072 and len(d['label']) == 131064
        source = np.r_[np.full(8, int(key.endswith('G'))), d['label']]
        boundaries = [0, *(np.flatnonzero(d['splice']) + 8).tolist(), len(raw)]
        segments = np.zeros(len(raw), dtype=bool)
        covered = [np.zeros(65536, dtype=bool) for _ in range(2)]
        for a, b in zip(boundaries, boundaries[1:]):
            s = source[a]
            assert (source[a:b] == s).all()
            lo = int(d['offset'][max(0, a-8)]) - (8 if a == 0 else 0)
            hi = lo + b - a
            assert raw[a:b] == self.shuffled[s][lo:hi]
            assert not covered[s][lo:hi].any()
            covered[s][lo:hi] = True
            for t in range(a+8, b):
                segments[t] = (lo+t-a)//128 == (lo+t-a-8)//128
        assert all(x.all() for x in covered)
        np.testing.assert_array_equal(segments[8:], d['intact'])
        np.testing.assert_array_equal(source[7:-1] != source[8:], d['switch'])
        routes = []
        groups = []
        counts = []
        for t in range(8, len(raw)):
            ending = raw[t-4:t]
            idx = self.table[code(ending)]
            routes.append(idx)
            p = (4*self.answers[raw[t-4:t+1]] + .1) / (4*self.totals[ending] + 2.7)
            counts.append(-math.log2(p))
            if source[t] or not segments[t]:
                groups.append(0)
            elif raw[t-8:t+1] in self.nine:
                groups.append(5)
            elif raw[t-8:t] in self.eight:
                groups.append(4)
            elif ending in self.ending:
                groups.append(3)
            elif idx in self.active:
                groups.append(2)
            else:
                groups.append(1)
        np.testing.assert_array_equal(groups, d['group'])
        np.testing.assert_allclose(counts, d['Counts'], atol=1e-12, rtol=0)
        routes = torch.from_numpy(np.asarray(routes))
        errors = {tag: neural_error(weights, routes, raw, d[tag]) for tag, weights in self.nets.items()}
        validate_gate(d, 'S4', 'Pair')
        validate_gate(d, 'Counts', 'Hybrid')
        direct = -np.log2(.5*np.exp2(-d['S4']) + .5*np.exp2(-d['G4']))
        np.testing.assert_allclose(direct, d['Static'], atol=1e-12, rtol=0)
        # Exploratory, after viewing all primary results. Keep all seams in the decision.
        post = {}
        for name, mask in [('intact', segments[8:]), ('seam', ~segments[8:])]:
            post[name] = dict(n=int(mask.sum()), Pair=float(d['Pair'][mask].mean()),
                              Hybrid=float(d['Hybrid'][mask].mean()),
                              contribution=float((d['Hybrid'][mask]-d['Pair'][mask]).sum()/len(mask)))
        assert abs(sum(v['contribution'] for v in post.values()) -
                   float(d['Hybrid'].mean()-d['Pair'].mean())) < 1e-12
        self.result[key] = dict(targets=len(routes), max_neural_error=errors,
                                post_hoc_all_sources=post)

    def save(self, out):
        (out / 'audit.json').write_text(json.dumps(self.result, indent=2, allow_nan=False)+'\n')
