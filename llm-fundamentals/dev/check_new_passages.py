"""Independent F00050 checks with literal strings, probability arithmetic and float64."""
from collections import Counter
import copy
import json
import math

import numpy as np
import torch

import check_endings
import check_suffix_tree
import fresh_excerpts as ex
import matched_text as mt


@torch.inference_mode()
def joint_error(net, raw, d):
    # This check uses padded fixed blocks. Prediction uses unpadded blocks.
    # A mismatch at the tail catches accidental attention to later symbols.
    x = torch.tensor(list(raw))
    stride = 121
    count = len(raw)-8
    padding = (-count) % stride
    blocks = torch.nn.functional.pad(x, (0, padding), value=32).unfold(0, 129, stride)
    assert blocks.shape == ((count+padding)//stride, 129)
    alpha = list(check_suffix_tree.ALPHABET)
    expected = []
    for chunk in blocks.split(32):
        p = net(chunk[:, :128])[0].softmax(dim=2)[:, 7:]
        truth = chunk[:, 8:]
        full = p.gather(2, truth.unsqueeze(2)).squeeze(2)
        allowed = full / p[:, :, alpha].sum(2)
        expected.append(torch.stack((truth, -torch.log2(full), -torch.log2(allowed)), dim=2))
    values = torch.cat(expected).view(-1, 3)[:count].numpy()
    np.testing.assert_array_equal(values[:, 0], list(raw[8:]))
    np.testing.assert_array_equal(d['history'], 8 + np.arange(count) % 121)
    errors = {name: float(np.max(np.abs(d[name]-values[:, j])))
              for j, name in enumerate(('Joint256', 'Joint27'), 1)}
    assert max(errors.values()) < 1e-4, errors
    return errors


def windows(raw):
    return (raw[i:i+128] for i in range(len(raw)-127))


class Audit:
    def __init__(self, models, train, old):
        joint, self.trees, self.table, self.nets, _ = models
        self.joint = copy.deepcopy(joint).double()
        self.train = train
        self.totals, self.answers = Counter(), Counter()
        for k in 'SG':
            raw = train[k]
            self.totals.update(raw[i-4:i] for i in range(8, len(raw)))
            self.answers.update(raw[i-4:i+1] for i in range(8, len(raw)))
        _, tests, _ = ex.corpus()
        for k in 'SG':
            assert old['end-'+k] == tests['end-'+k].tobytes()
        self.results = {}
        self.sampled = {}

    def source(self, name, data):
        self.sampled[name] = {}
        for factor, tree in [('D', 1), ('8D', 8)]:
            check = check_suffix_tree.audit(self.train, data, self.trees[factor].score, tree)
            self.sampled[name][factor] = check['worst']

    def check(self, name, key, data, d):
        raw = d['raw'].tobytes()
        unique = set(windows(raw))
        for corpus in self.train.values():
            assert unique.isdisjoint(windows(corpus))
        first = int(key[-1] == 'G')
        labels = np.r_[np.full(8, first), d['label']]
        assert set(labels.tolist()) == ({0, 1} if '-' in key else {first})
        for idx in set(labels.tolist()):
            assert d['raw'][labels == idx].tobytes() == data['SG'[idx]]
        np.testing.assert_array_equal(d['switch'], labels[8:] != labels[7:-1])
        routes = []
        counts = []
        for t in range(8, len(raw)):
            x = raw[t-4:t]
            routes.append(self.table[check_endings.code(x)])
            counts.append(-math.log2((4*self.answers[raw[t-4:t+1]]+.1) / (4*self.totals[x]+2.7)))
        np.testing.assert_allclose(counts, d['Counts'], atol=1e-12, rtol=0)
        ids = torch.from_numpy(np.asarray(routes))
        max_error = {tag: check_endings.neural_error(weights, ids, raw, d[tag])
                     for tag, weights in self.nets.items()}
        check_endings.validate_gate(d, 'S4', 'Pair')
        check_endings.validate_gate(d, 'Counts', 'Hybrid')
        max_error.update(joint_error(self.joint, raw, d))
        self.results[name+'-'+key] = dict(targets=len(routes), max_neural_error=max_error)

    def save(self, out):
        report = dict(trees=self.sampled, passes=self.results)
        (out/'audit.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
