from itertools import product
import unittest

import cue_branches as prior
import find_cue as f


class Tests(unittest.TestCase):
    def test_uniform_conditional_menus(self):
        self.assertEqual([len(v) for v in f.MENUS.values()], [180]*4)
        self.assertEqual(sorted(p for menu in f.MENUS.values() for p in menu), list(f.ORDERS))

    def test_temporal_pairs_survive_all_gaps(self):
        for order in f.ORDERS:
            expected = {a+b: int(order.index(a) > order.index(b)) for a, b in f.CUES}
            long = f.opening(order, f.GAPS)
            self.assertEqual(f.directions(order), expected)
            self.assertEqual(f.directions(long), expected)
            self.assertEqual([f.direction(long, c) for c in f.CUES], list(expected.values()))
        with self.assertRaises(ValueError):
            f.directions("ABCDED")

    def test_swap_changes_one_comparison_only(self):
        count = 0
        for order in f.ORDERS:
            if "AB" in order:
                a = f.directions(order)
                b = f.directions(order.replace("AB", "BA"))
                self.assertEqual([k for k in a if a[k] != b[k]], ["AB"])
                count += 1
        self.assertEqual(count, 120)

    def test_discovery_order_and_receiver_match_column22(self):
        for axes in ((0, 3), (2, 5), (0,), (5,)):
            cell = f.Channel(axes)
            sender = prior.Gate(2**len(axes), axes)
            receiver = prior.Receiver()
            for row in product((1, 0), repeat=6):
                expected = sender.send(row, learn=True)
                msg, output = cell.forecast(row, True)
                self.assertEqual((msg, output), (expected, receiver.predict(expected)))
                y = row[1] ^ row[2] ^ row[5]
                cell.receive(msg, int(y == output), True)
                receiver.update(msg, 0, y)
            state = cell.snapshot()
            self.assertEqual(state["votes"], receiver.votes[:2**len(axes)])
            self.assertEqual(state["pooled"], receiver.pooled)
            for row in product((0, 1), repeat=6):
                msg, output = cell.forecast(row, False)
                self.assertEqual(output, f.forecast(state, row))
                cell.receive(msg, 1-output, False)
            self.assertEqual(state, cell.snapshot())

    def test_one_bit_return(self):
        for target in (0, 1):
            for guess in (0, 1):
                channel = f.Channel((0,))
                expected = 0
                for y in (guess, target):
                    msg, prediction = channel.forecast((1,), True)
                    channel.receive(msg, int(y == prediction), True)
                    expected += 2*y-1
                    self.assertEqual(channel.votes[0], expected)
                with self.assertRaises(ValueError):
                    channel.receive(0, 2, True)

    def test_private_banks_and_hidden_input(self):
        model = f.Competition()
        with self.assertRaises(ValueError):
            model.query("ABCDEF", (0,)*7, True)
        calls = model.query("ABCDEF", (0,)*6, True)
        self.assertEqual(len(calls), 690)
        self.assertEqual(len({id(c) for c, _, _ in calls}), 690)
        self.assertTrue(all(not c.votes for c in model.branches["AB"][1].all))
        self.assertEqual(len(model.query("ABCDEF", (0,)*6, False)), 240)

    def test_four_win_gates_and_ties(self):
        def votes(m, n):
            return [(i%2, [1, int(i >= 2*m), int(i >= 2*n), int(i >= 4)]) for i in range(512)]
        gate = f.decision(votes(4, 5))
        self.assertTrue(gate["split"])
        self.assertTrue(all(row["complete"] for row in gate["branches"]))
        self.assertFalse(f.decision(votes(3, 7))["branches"][0]["complete"])
        self.assertFalse(f.decision(votes(9, 3))["branches"][1]["complete"])
        feedback = votes(4,4)
        feedback[0][1][-1] = 1
        self.assertFalse(f.decision(feedback)["split"])
        self.assertEqual(f.leaders([0, 5, 3, 5]), [1, 3])

    def test_deployment_fallback_is_directional(self):
        def fixed(value, fallback):
            return dict(axes=(0,1), symbols=list(range(4)), table=[value]*4, fallback=fallback)
        cue = dict(cue="DF", banks={"DF":[dict(winner=fixed(0,1)),dict(winner=fixed(1,0))]},
                   pooled=dict(winner=fixed(0,0)))
        gate = dict(split=True, branches=[dict(complete=False),dict(complete=True)])
        self.assertEqual(f.deployed(cue,gate,"ABCDEF",(0,)*6),(0,1))
        self.assertEqual(f.deployed(cue,gate,"ABCEDF",(0,)*6),(0,1))
        self.assertEqual(f.deployed(cue,gate,"ABCFED",(0,)*6),(1,1))
        gate["split"] = False
        self.assertEqual(f.deployed(cue,gate,"ABCFED",(0,)*6),(0,0))

    def test_same_scene_can_teach_two_different_targets(self):
        r = (1, 0, 1, 1, 0, 0, 1)
        self.assertEqual([f.target("ABCDEF", r, h) for h in (False, True)], [0,1])
        self.assertEqual([f.target("BACDEF", r, h) for h in (False, True)], [0,0])
