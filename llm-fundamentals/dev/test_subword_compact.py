"""F304. Scoring controls and byte-only tests. No checkpoints."""
import unittest

import numpy as np

from audit280 import pack_reference, unpack_reference
import bridge_probe as bridge
import compact_probe as probe


def controls():
    eye = np.tile(np.eye(4), (2, 1, 1))
    labels = dict(truth=np.tile(np.arange(4), (2, 1)),
                  rival=np.tile([1, 0, 3, 2], (2, 1)), exact=np.ones((2, 4), dtype=bool))
    reads = np.arange(8)[:, None].repeat(64, 1)
    targets = dict(passage=reads.reshape(2, 4, 64), query=reads[:, :16].reshape(2, 4, 16))
    cases = [(eye, reads, 1., 1.), (eye*0, reads, .5, .25),
             (-eye, reads, 0., 0.), (eye, np.roll(reads, 1, 0), 0., 0.),
             (eye, reads*0+42, 0., 0.)]
    for matrix, pred, pair, four in cases:
        votes = {n+'_votes':v for n, v in bridge.choices(matrix, labels)}
        scores = probe.returns(votes, labels, targets, dict(pp=pred, qp=pred[:, :16]))
        for direction in ('forward', 'backward'):
            for key, expected in [('two', pair), ('four', four)]:
                z = scores[key][direction]
                assert z['returned']['estimate'] == expected
                assert z['gain']['estimate'] == expected-z['uniform']
    partial = reads.copy()
    partial[:, ::2] += 1
    assert probe.accuracy(reads, partial)['token'] == .5
    votes = {n+'_votes':v for n, v in bridge.choices(eye, labels)}
    z = probe.returns(votes, labels, targets, dict(pp=partial, qp=reads[:, :16]))
    assert z['two']['forward']['returned']['estimate'] == .5
    assert z['two']['backward']['returned']['estimate'] == 1.
    # Only the marker opposite each query matters.
    same = np.stack([eye, eye], axis=1)
    restored = np.ones(16, bool).reshape(2, 2, 4)
    restored[:, 0] = False
    for x, goal in [(same, .5), (same*0, .125), (-same, 0.)]:
        z = probe.marker(x, restored)
        assert z['joint']['estimate'] == goal and z['gain']['estimate'] == goal-.125
    same[:, 1] = -eye
    assert probe.marker(same, restored)['joint']['estimate'] == .5


class Tests(unittest.TestCase):
    def test_controls(self):
        controls()

    def test_direction(self):
        # Non-self-inverse matching. Only passage #2 and query #1 survive.
        t = np.array([[1, 2, 3, 0]])
        votes = np.eye(4)[t]
        q, p = np.zeros((1, 4, 16)), np.zeros((1, 4, 64))
        q[0, 1], p[0, 2] = 1., 1.
        v = dict(four_votes=np.stack([votes, votes.transpose(0, 2, 1)], axis=1))
        r = probe.returns(v, dict(truth=t), dict(query=q, passage=p),
                          dict(qp=np.ones((4, 16)), pp=np.ones((4, 64))))
        for key in ('forward', 'backward'):
            assert r['four'][key]['returned']['estimate'] == .25
        # Deliberately steer just the query with a true readable destination away.
        v['four_votes'][0, 0, 1] = [1., 0., 0., 0.]
        r = probe.returns(v, dict(truth=t), dict(query=q, passage=p),
                          dict(qp=np.ones((4, 16)), pp=np.ones((4, 64))))
        assert r['four']['forward']['returned']['estimate'] == 0
        assert r['four']['backward']['returned']['estimate'] == .25

    def test_fidelity(self):
        ids = np.repeat(np.arange(16)[:, None], 16, 1)
        positions = np.arange(16)
        pred = ids.copy()
        pred[positions, positions] += 1
        z = probe.accuracy(ids, pred, positions)
        assert z['marker'] == 0 and z['other'] == 1
        assert z['token'] == 15/16 and z['leaf'] == .5 and z['exact'] == z['donor'] == 0

    def test_hybrid(self):
        import torch
        import trit_wire
        x = torch.linspace(-.15, .15, 2*256*32).reshape(32, 2, 256)
        w = trit_wire.pack(x, 'Hybrid')
        assert w.nbytes == 96*32
        np.testing.assert_array_equal(w, pack_reference(x.numpy(), 'Hybrid'))
        y = trit_wire.unpack(w, 'Hybrid', 'cpu').numpy()
        np.testing.assert_array_equal(y, unpack_reference(w, 'Hybrid'))

    def test_gate(self):
        scores = dict(estimate=.55, ci95=[.5001, .63], forward=.60, backward=.501)
        spread = dict(query=dict(collapsed=False), passage=dict(collapsed=False))
        v = dict(hard=dict(Synopsis=dict(key=dict(two=scores), spread=spread), Raw=dict(spread=spread)))
        c = {k:dict(two=dict(ci95=[.01, .05])) for k in ('Raw', 'Shift', 'MeanSynopsis', 'MeanRaw', 'Trigram')}
        p = dict(hard=dict(Synopsis=c))
        f = dict(hard=dict(passage=dict(token=.80, donor=.50)))
        gain = dict(ci95=[.01, .03])
        g = dict(hard=dict(Synopsis=dict(two=dict(forward=dict(gain=gain)))))
        def decision():
            return probe.decision(v, p, f, g)
        assert decision()['decision'] == 'success' and not decision()['lexical_target']
        gain['ci95'][0] = 0
        assert decision()['decision'] == 'negative'
        gain['ci95'][0] = .01
        spread['passage']['collapsed'] = True
        assert decision()['decision'] == 'negative'
        spread['passage']['collapsed'] = False
        c['MeanSynopsis']['two']['ci95'][0] = -.05
        assert not decision()['retained'] and decision()['decision'] == 'success'


if __name__ == '__main__':
    unittest.main()
