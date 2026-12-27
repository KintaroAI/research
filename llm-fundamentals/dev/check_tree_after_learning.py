"""Independent CPU checks for F00054. No packed context keys or training steps."""
from collections import Counter
import copy
import json
import math

import numpy as np
import torch

import matched_text
import check_suffix_tree as literal


def direct_tree(tests):
    """Visit every target by literal row and position. Keep row boundaries intact."""
    train, _, _ = matched_text.corpora()
    query = []
    slices = {}
    for tag, rows in tests.items():
        start = len(query)
        for row in rows:
            text = row.tobytes()
            query.extend(text[t-8:t+1] for t in range(8, len(text)))
        slices[tag] = slice(start, len(query))
    # Track a full distribution at endpoint and interior checks, the scored answer
    # everywhere else. These counters are recomputed only to verify the archive.
    sample = {k for s in slices.values() for k in
              np.linspace(s.start, s.stop-1, 16, dtype=np.int64)}
    vectors = {k: np.full(27, 1/27) for k in sample}
    p = np.full(len(query), 1/27)
    for depth in range(9):
        tables = {q[8-depth:8]: Counter() for q in query}
        for source in 'SG':
            raw = train[source]
            for i in range(8, len(raw)):
                row = tables.get(raw[i-depth:i])
                if row is not None:
                    row[raw[i]] += 1
        for i, q in enumerate(query):
            row = tables[q[8-depth:8]]
            if row:
                a, b = row.total(), 8*len(row)
                p[i] = (row[q[8]] + b*p[i]) / (a+b)
                if i in sample:
                    counts = np.asarray([row[c] for c in literal.ALPHABET])
                    vectors[i] = (counts+b*vectors[i])/(a+b)
    for i, v in vectors.items():
        assert abs(v.sum()-1.) < 1e-12 and np.all(v > 0)
        assert abs(v[literal.ALPHABET.index(query[i][-1])]-p[i]) < 1e-12
    return {k: -np.log2(p[sl]).reshape(len(tests[k]), 121) for k, sl in slices.items()}


def check_gate(scores):
    prior = .5
    maximum = 0.
    for live, saved, weight, loss in zip(*(scores[k].flat for k in ('Live', 'Saved', 'Prior', 'Pair'))):
        terms = ((1.-prior)*2.**(-live), prior*2.**(-saved))
        observed = sum(terms)
        maximum = max(maximum, abs(weight-prior), abs(loss+math.log2(observed)))
        prior = (terms[0]+255*terms[1])/(256*observed)
    assert maximum < 1e-10
    return float(maximum)


@torch.inference_mode()
def network_check(model, rows, native, restricted):
    # Different batching, float64 logits and direct normalization of byte masses.
    seq = torch.tensor(rows, dtype=torch.long)
    alphabet = list(literal.ALPHABET)
    values = []
    for batch in seq.split(17):
        probs = model(batch[:, :128])[0].softmax(2)
        p = probs.gather(2, batch[:, 1:, None]).squeeze(2)
        total = probs[:, :, alphabet].sum(2)
        assert (probs.sum(2)-1.).abs().max() < 1e-12 and total.min() > 0
        values.append(-torch.log2(torch.stack([p, p/total], dim=2)))
    result = torch.cat(values).numpy()
    delta = float(np.max(np.abs(result - np.stack([native, restricted], axis=2))))
    assert delta < 1e-4
    # At row starts, ends and within rows, replacing the answer and all future
    # inputs must preserve the prediction. A prefix in isolation must match too.
    for r, t in ((0,1), (0,8), (1,8), (len(rows)//2,32), (-1,127), (-1,128)):
        x = seq[r, :-1]
        altered = x.clone()
        altered[t:] = (x[t:] + 1) % 256
        a, b = model(torch.stack([x, altered]))[0][:, t-1]
        reference = model(x[None,:t])[0][0,-1]
        torch.testing.assert_close(a, b, rtol=0, atol=1e-10)
        torch.testing.assert_close(a, reference, rtol=0, atol=1e-10)
        truth = seq[r, t]
        expected = -math.log2(float(reference.softmax(0)[truth]))
        assert abs(expected-result[r, t-1, 0]) < 1e-10
    return delta


class Audit:
    def __init__(self, tests):
        self.tree = direct_tree(tests)
        self.report = {}

    def load(self, models):
        self.models = {k: copy.deepcopy(net).double() for k, net in models.items()}

    def check(self, prefix, rows, native, restricted, matched):
        tag = prefix.split('-', 1)[1]
        tree = self.tree[tag]
        np.testing.assert_allclose(tree, matched['Tree'], atol=1e-12, rtol=0)
        neural = {k: network_check(net, rows, native[k], restricted[k])
                  for k, net in self.models.items()}
        maximum = max(check_gate(native), check_gate(restricted))
        columns = np.arange(8, rows.shape[1])-1
        for key in ('Pair', 'Single', 'Live', 'Saved', 'Prior'):
            np.testing.assert_array_equal(restricted[key][:, columns], matched[key])
        for key in ('Pair', 'Single'):
            p = .75*np.exp2(-tree)+.25*np.exp2(-restricted[key][:, columns])
            np.testing.assert_allclose(-np.log2(p), matched['Tree'+key], rtol=0, atol=1e-12)
        self.report[prefix] = dict(full_targets=len(rows)*128, matched_targets=int(tree.size),
                                   max_network_error=neural, max_gate_error=maximum)

    def save(self, out):
        (out/'audit.json').write_text(json.dumps(self.report, indent=2, allow_nan=False)+'\n')
