import copy
import unittest

import four_links as f
import learned_neighbors as old


class FourLinks(unittest.TestCase):
    def test_matched_layout(self):
        for seed in old.SEEDS:
            cfg, six = f.setup(seed), old.setup(seed)
            self.assertEqual(dict(cfg, fixed=six["fixed"]), six)
            for a, b in zip(cfg["fixed"], six["fixed"], strict=True):
                self.assertEqual(len(a), 4)
                self.assertTrue(set(a) < set(b))

    def test_sender_ties_and_permutation(self):
        cfg = f.setup(3201)
        scores = [dict(Adjusted=[0]*i+[1]*6+[0]*(18-i), Raw=[1]*24) for i in range(8)]
        adj = f.select("Adjusted", cfg, scores)
        self.assertEqual(adj, [list(range(i, i+4)) for i in range(8)])
        self.assertEqual([adj[i] for i in cfg["permutation"]], f.select("Shuffled", cfg, scores))
        self.assertEqual(f.select("Raw", cfg, scores), [[0, 1, 2, 3]]*8)

    def test_restricted_predictions(self):
        cfg = f.setup(3201)
        rows = list(old.stream(3201, cfg["layout"], False))[:130]
        before = copy.deepcopy(rows)
        rec = f.train("Adjusted", cfg, rows, False)
        self.assertEqual(rows, before)
        for j, logs in enumerate(rec["trace"]):
            allowed = set(rec["links"][j])
            self.assertEqual(len(allowed), 4)
            for checks, *_ in logs[128:]:
                self.assertEqual(len(set(checks)), 2)
                self.assertTrue(all(set(old.PAIRS[i]) <= allowed for i in checks))
        rows[128][1][:] = [1-y for y in rows[128][1]]
        after = f.train("Adjusted", cfg, rows, False)
        self.assertEqual(rec["links"], after["links"])
        for a, b in zip(rec["trace"], after["trace"], strict=True):
            self.assertEqual(a[:129], b[:129])

    def test_gate(self):
        def trial(x, y):
            return dict(checks={"Raw": True}, profiles={
                "Adjusted": [dict(originals=x)], "Raw": [dict(originals=y, rhythm=1)]})
        cases = {"x": trial(2,1)}
        self.assertTrue(f.decision(cases, {"Raw": True})["advantage"])
        self.assertFalse(f.decision(cases, {"Raw": False})["advantage"])
        cases.update(y=trial(1,2))
        self.assertFalse(f.decision(cases, {"Raw": True})["advantage"])
