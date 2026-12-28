"""Independent CPU fixtures for the F113 audit."""
import unittest

import numpy as np
import torch

import verify_protect as v


class Selection(unittest.TestCase):
    def test_invitations_use_32_targets_and_include_cutoff(self):
        bi = np.zeros((27, 27, 2))
        bi[0, 1, 0], bi[0, 2, 1], bi[0, 3, 0] = 8, 9, 9
        tri = np.zeros((27, 27, 27, 2))
        tri[0, 0, 26, 1] = 100.
        rows = np.full((3, 129), 32, np.uint8)
        rows[:, 1] = [97, 98, 99]
        rows[:, 33:] = 122
        invited = v.invitations(rows, (bi, tri, .25))
        np.testing.assert_array_equal(invited, [[1]*4, [1, 1, 0, 0], [0, 0, 1, 1]])
        raw = np.ones((3, 128, 4), np.float32)
        raw[1, :, 3] = 0
        raw[2, :, 0] = 0
        raw[0, 32:, 0] = 10
        ids, (_, bpc) = v.originals(raw, invited)
        np.testing.assert_array_equal(ids, [0, 0, 2])
        np.testing.assert_allclose(bpc*v.LN2, [10, 1, 1])

    def test_alarm_history_and_first_observation(self):
        # The old window excludes the oldest observation after the first update.
        ids = np.zeros(289, int)
        ids[-24:] = 1
        ids[:64] = 1
        self.assertIsNone(v.alarm(ids[:288]))
        self.assertEqual(v.alarm(ids), 1)
        ids[64] = 1
        self.assertIsNone(v.alarm(ids))            # exactly 64 old wins
        ids[64] = ids[-24] = 0
        self.assertIsNone(v.alarm(ids))            # only 23 recent wins
        self.assertEqual(v.alarm(np.r_[ids, 1, np.zeros(100, int)]), 2)
        self.assertIsNone(v.alarm(np.ones(512, int)))  # old dominance

    def test_trial_only_last_32_suffixes_and_first_pass(self):
        moving = np.zeros((192, 128), np.float32)
        moving[64:96] = 30
        candidate = np.full((3, 32, 128), .04*v.LN2, np.float32)
        candidate[0, :, 32:] = .02999*v.LN2
        candidate[:, :, :32] = 10
        self.assertEqual(v.trial_end(moving, candidate), 128)
        self.assertIsNone(v.trial_end(moving[:64], candidate[:1]))
        for trigger, expected in ((None, None), (63, 0), (64, 64), (65, 64)):
            active, stamp = v.schedule(trigger, 128)
            self.assertEqual(stamp['Recent'], expected)
            self.assertEqual(stamp['Now'], trigger)
            self.assertEqual(active['Recent'], trigger)
            self.assertEqual((active['Trial'], stamp['Trial']), (128, 64))

    def test_activation_and_strict_hurdles(self):
        first = (np.full(5, 4*v.LN2), np.full(5, 4.))
        moving = (np.array([4, 4, 2, 1, 1])*v.LN2, np.full(5, 3.))
        backup = (np.array([0, 2, 4, 1, .5])*v.LN2, np.full(5, 9.))
        who, bpc, _ = v.route(first, moving, backup, 1, 2)
        np.testing.assert_array_equal(who, [0, 0, 0, 1, 2])
        np.testing.assert_array_equal(bpc, [4, 4, 4, 3, 9])
        backup[1][:] = 0
        np.testing.assert_array_equal(who, v.route(first, moving, backup, 1, 2)[0])
        np.testing.assert_array_equal(v.route(first, moving, backup, 1, 0)[0], [0, 2, 1, 1, 2])

    def test_saved_diagnostics_cannot_activate_a_policy_early(self):
        def one(prefix, bpc):
            return np.full(3584, prefix), np.full(3584, bpc)
        active, stamps = v.schedule(283, 320)
        saved = {0: one(0, 2.), 256: one(0, 3.), 283: one(0, 4.)}
        for n in (276, 283, 319, 320):
            groups = v.probe(n, 2, one(6, 1.), one(2, 5.), saved, active, stamps)
            self.assertEqual(groups['Recent']['H']['wins'], 512 if n >= 283 else 0)
            self.assertEqual(groups['Trial']['end-S']['wins'], 256 if n >= 320 else 0)
            self.assertEqual(groups['Saved_256']['H']['wins'], 0)
            self.assertEqual(groups['Saved_256']['H']['bpc'], 3.)
            self.assertEqual(groups['None']['H']['bpc'], 5.)

    def test_online_windows_exclude_the_trigger_row(self):
        def one(p, b):
            return np.full(v.END, p), np.full(v.END, b)
        start = 276+v.DURATION
        active, stamps = v.schedule(start, None)
        saved = {n: one(0, 3.) for n in stamps.values() if n is not None}
        scores, costs = v.online(276, one(4, 1.), one(4, 2.), saved, active, stamps,
                                 np.ones((v.END, 4), bool))
        self.assertEqual(costs['Recent']['backup_prefixes'], v.END-start)
        self.assertEqual(costs['Trial']['trial_rows'], v.END//2)
        recent = scores['Recent']
        self.assertEqual(recent['change']['wins'], 0)
        self.assertEqual(recent['return']['wins'], 64)
        self.assertEqual(recent['back']['wins'], v.END-start)
        self.assertEqual(recent['return']['vs_none'], 2.)
        self.assertEqual(scores['Store']['first']['wins'], 64)
        self.assertEqual(scores['Trial']['all']['wins'], 0)


class Audit(unittest.TestCase):
    def test_primary_gates_and_plain_economy(self):
        offset = 276
        times = (offset, offset+v.DURATION, v.END)
        online = {m: {'change': {'vs_none': .03}, 'return': {'bpc': 1.}} for m in v.POLICIES}
        probes = {str(n): {'2': {m: {k: {'bpc': 1., 'vs_none': 0.} for k in v.GROUPS}
                                     for m in (*v.POLICIES, 'Original')}} for n in times}
        mid = probes[str(times[1])]['2']
        mid['None']['H']['bpc'] = mid['Now']['H']['bpc'] = 1.04
        mid['Recent']['H']['vs_none'] = -.04
        mid['Recent']['Hio']['bpc'] = .95
        result = v.gates('Early', 'Recent', offset+1, online, probes)
        self.assertTrue(result['pass'] and result['useful'] and result['earlier'])
        self.assertFalse(result['both'])
        self.assertFalse(v.gates('Early', 'Recent', offset, online, probes)['pass'])
        self.assertFalse(v.gates('Early', 'Recent', times[1]+1, online, probes)['pass'])
        self.assertTrue(v.gates('Early', 'Recent', times[1], online, probes)['pass'])
        probes[str(v.END)]['2']['Recent']['end-G']['bpc'] = 1.031
        self.assertFalse(v.gates('Early', 'Recent', times[1], online, probes)['pass'])
        self.assertTrue(v.gates('Plain', 'Recent', None, online, probes)['pass'])
        self.assertFalse(v.gates('Plain', 'Recent', v.END, online, probes)['pass'])

    def test_peak_lasting_and_last_step_costs(self):
        choices = np.ones(v.END, int)
        choices[0] = 0
        mask = np.ones((v.END, 2), bool)
        for name, start, writes, trials in [('Recent', v.END, 513, 0), ('Recent', None, 512, 0),
                                             ('Trial', 64, 1, 32), ('Trial', None, 512, 16384),
                                             ('Store', 0, 1, 0), ('Now', None, 0, 0)]:
            r = v.charges(name, start, choices, mask)
            self.assertEqual(r['writes'], writes)
            self.assertEqual(r['trial_rows'], trials)
            self.assertEqual(r['peak'], int(writes > 0))
            self.assertEqual(r['retained'], int(start is not None))
            calls = 0 if start is None else v.END-start
            self.assertEqual(r['targets'], v.END*192+calls*32+trials*128+96)

    def test_reject_nonfinite_scores_wrong_values_and_changed_arrays(self):
        with self.assertRaises(AssertionError):
            v.losses(np.array([np.inf], np.float32), (1,))
        with self.assertRaises(AssertionError):
            v.check({'score': 1.2}, {'score': 1.25}, 'summary')
        with self.assertRaises(AssertionError):
            v.check({'pass': 1}, {'pass': True}, 'decision')
        with self.assertRaises(AssertionError):
            v.identical(np.array([0.]), np.array([-0.]), 'bit mismatch')

    def test_weight_moment_and_clock_changes(self):
        zeros = torch.zeros(562176)
        item = dict(step=torch.tensor(101.), exp_avg=zeros.clone(), exp_avg_sq=zeros.clone())
        group = dict(params=[0], lr=1e-4, betas=(.9, .99), weight_decay=0)
        state = [dict(step=101, model={'x': zeros}, opt=dict(param_groups=[group], state={0: item}))]
        before = v.fingerprint(state)
        item['exp_avg'][0] = .01
        self.assertNotEqual(v.fingerprint(state)['optimizers'], before['optimizers'])
        zeros[0] = 1.
        self.assertNotEqual(v.fingerprint(state)['models'], before['models'])
        item['step'].fill_(102.)
        with self.assertRaises(AssertionError):
            v.fingerprint(state)


if __name__ == '__main__':
    unittest.main()
