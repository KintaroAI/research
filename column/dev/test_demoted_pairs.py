from random import Random
import unittest

import demoted_pairs as c
import check_demoted_pairs as verifier


class LocalTurn(unittest.TestCase):
    @staticmethod
    def setup():
        net = c.Local()
        net.connect([0, 1, 2, 3])
        return net, list(net.cells)

    def test_demoted_leader_iff_all_demoted(self):
        net, ids = self.setup()
        for mask in range(64):
            for n, i in enumerate(ids):
                net.cells[i].retired = bool(mask & (1<<n))
                net.keys[i] = net.priority(net.cells[i])
            net.lead = max(net.keys, key=net.keys.get)
            self.assertEqual(net.cells[net.lead].retired, mask == 63)

    def test_clocks_progress_in_both_modes(self):
        net, ids = self.setup()
        net.cells[ids[1]].seen = 40
        self.assertEqual(net.choose(2), [ids[0], ids[2]])
        self.assertEqual(net.last.tolist(), [1, 0, 1, 0, 0, 0])
        for cell in net.cells.values():
            cell.retired = True
        self.assertEqual(net.choose(2), [ids[0], ids[1]])
        net.cells[ids[0]].retired = None
        self.assertEqual(net.choose(2), [ids[0], ids[2]])
        net.cells[ids[0]].retired = True
        self.assertEqual(net.choose(2), [ids[0], ids[3]])
        self.assertEqual(net.last.tolist(), [4, 2, 3, 4, 0, 0])

    def test_choices_independent_of_current_input(self):
        a, _ = self.setup()
        b, _ = self.setup()
        self.assertEqual(a.predict([1]*24,2)[1], b.predict([0]*24,2)[1])
        with self.assertRaises(ValueError):
            a.predict([0]*24,2)
        self.assertEqual(a.clock, 1)

    def test_audit_and_branch_codes(self):
        net, ids = self.setup()
        r = Random(67)
        trace = [[[ids[0], ids[1]], "....", 0, 0] for _ in range(128)]
        net.cells[ids[0]].seen = net.cells[ids[1]].seen = 128
        for t in range(512):
            net.lead = r.choice(ids)
            low = t%3 == 0
            for cell in net.cells.values():
                cell.retired = low
            chosen = net.choose(2)
            trace.append([chosen, "....", int(low), 0])
            for i in chosen:
                net.cells[i].seen += 1
        codes = c.branches(trace, [0, 1, 2, 3])
        self.assertEqual(set(codes), set("CcWw"))
        queue = verifier.Queue({"Adjusted": dict(trace=[trace])}, {"Adjusted": [dict(branches=codes)]})
        seen = [0]*276
        for t, (active, *_) in enumerate(trace):
            if t>=128:
                self.assertEqual(active[1], queue(0, t, ids, active[0], seen))
            for i in active:
                seen[i] += 1

    def test_duplicate_schedules_fail_mechanism_claim(self):
        def row(n, state):
            return dict(details={"Adjusted": [dict(exits=[{}]*n,end=state)]})
        case = {"Wait": row(2, "original"), "Local": row(1, "original")}
        self.assertTrue(c.mechanism({"trial":case})["passes"])
        case["Local"] = row(2, "original")
        self.assertFalse(c.mechanism({"trial":case})["passes"])
        case["Local"] = row(1, "copy")
        self.assertFalse(c.mechanism({"trial":case})["passes"])


if __name__ == "__main__":
    unittest.main()
