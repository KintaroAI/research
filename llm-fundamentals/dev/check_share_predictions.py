"""Independent checks on the F00052 paired boundaries and probability mixtures."""
from bisect import bisect_left
import copy
import json

import numpy as np
import torch

import check_new_passages as joint_checks
import check_suffix_tree as literal


def check_words(raw, ends, old):
    slots = [i for i in range(1, len(raw)) if raw[i-1] == 32]
    assert all(raw[t-1] == 32 for t in ends)
    def closest(t):
        j = bisect_left(slots, t)
        return min(slots[max(0, j-1):j+1], key=lambda p: (abs(p-t), p))
    baseline = [closest(t) for t in old]
    if len(set(baseline)) == len(old):
        np.testing.assert_array_equal(baseline, ends)
        return False
    # Independent prefix recurrence. Exhaustive small tests also check tie order.
    costs = [0] + [10**12]*len(old)
    for site in slots:
        for i in range(len(old), 0, -1):
            costs[i] = min(costs[i], costs[i-1] + abs(int(old[i-1])-site))
    assert abs(ends-old).sum() == costs[-1]
    return True


def probabilities(d):
    tree, joint = np.exp2(-d['Tree']), np.exp2(-d['Joint27'])
    for w, name in [(.25, 'Quarter'), (.5, 'Half')]:
        direct = -np.log2((1-w)*tree+w*joint)
        np.testing.assert_allclose(direct, d[name], rtol=0, atol=1e-12)
    weights, bits = [], []
    mass = np.array([.5, .5])
    transition = np.array([[255, 1], [1, 255]]) / 256
    for a, b in zip(tree, joint):
        weights.append(mass[1])
        u = mass*[a, b]
        norm = u.sum()
        bits.append(-np.log2(norm))
        mass = (u/norm) @ transition
    np.testing.assert_allclose(weights, d['prior'], atol=1e-10, rtol=0)
    np.testing.assert_allclose(bits, d['Filter'], atol=1e-10, rtol=0)


class Audit:
    def __init__(self, train, joint, tree):
        self.train = train
        self.joint = copy.deepcopy(joint).double()
        self.tree = tree
        self.reference = {}
        self.report = {}
        self.calls = []
        self.windows = set()

    def check(self, stage, tag, data, d):
        raw = d['raw'].tobytes()
        self.windows.update(joint_checks.windows(raw))
        lengths = d['sizes']
        roles = d['roles']
        labels = d['labels']
        assert len(labels) == len(raw) and (lengths > 0).all()
        assert b'  ' not in raw or stage == 'original'
        np.testing.assert_array_equal(np.repeat(roles, lengths), labels)
        events = np.flatnonzero(labels[:-1] != labels[1:])+1
        np.testing.assert_array_equal(events, d['cuts'])
        if stage == 'original':
            self.reference[tag] = (roles, lengths)
        original_roles, original_lengths = self.reference[tag]
        np.testing.assert_array_equal(original_roles, roles)
        collisions = 0
        for idx in set(labels.tolist()):
            content = data['SG'[idx]]
            assert d['raw'][labels == idx].tobytes() == content
            before = original_lengths[roles == idx].cumsum()
            after = lengths[roles == idx].cumsum()
            assert before[-1] == after[-1] == len(content)
            np.testing.assert_array_equal(after-before, d['shift'][roles == idx])
            if stage == 'words':
                collisions += check_words(content, after[:-1], before[:-1])
        errors = joint_checks.joint_error(self.joint, raw, d)
        probabilities(d)
        # Test complete distributions at endpoints, within blocks and near changes.
        positions = np.unique(np.r_[np.linspace(8, len(raw)-1, 17, dtype=int), 128, 129,
                                    events[:4], events[-4:]])
        for t in positions:
            self.calls.append((raw[t-8:t], raw[t], raw[t-8-((t-8)%121):t],
                               [d[k][t-8] for k in ('Tree', 'Joint27', 'Quarter', 'Half', 'Filter')],
                               d['prior'][t-8]))
        self.report[stage+'-'+tag] = dict(targets=len(raw)-8, checks=len(positions),
                                         collision_sources=int(collisions), joint_errors=errors)

    @torch.inference_mode()
    def save(self, out):
        for passage in self.train.values():
            assert self.windows.isdisjoint(joint_checks.windows(passage))
        tables = literal._tallies(self.train, [c[0] for c in self.calls])
        alpha = list(literal.ALPHABET)
        worst = 0.
        for context, answer, prefix, scores, w in self.calls:
            a = literal._expected(context, tables, 8)['tree8']
            b = self.joint(torch.tensor([list(prefix)]))[0][0, -1, alpha].softmax(0).numpy()
            p = np.stack([a, b, .75*a+.25*b, .5*(a+b), (1-w)*a+w*b])
            np.testing.assert_allclose(p.sum(axis=1), 1., atol=1e-12, rtol=0)
            assert (p > 0).all()
            costs = -np.log2(p[:, alpha.index(answer)])
            worst = max(worst, float(abs(costs-scores).max()))
        assert worst < 1e-4
        summary = dict(cases=self.report, distributions=len(self.calls)*5,
                       max_sample_error=worst, distinct_windows=len(self.windows))
        (out/'audit.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
