"""Independent CPU checks for F00024."""

import math
import unittest

import module_cross as mc
import torch


class TestCross(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)

    def test_partition_and_all_combinations(self):
        old = mc.te.Model(2000, 10, seed=1).state_dict()
        new = {name: value + 7 for name, value in old.items()}
        expected = {"E": 49152, "F": 512000, "R": 461824}
        self.assertEqual(mc.sizes(old, 2000), expected)
        self.assertEqual(len(set(mc.COMBINATIONS)), 8)
        for key in mc.COMBINATIONS:
            result = mc.mix(old, new, key)
            self.assertEqual(old.keys(), result.keys())
            for k, value in result.items():
                group = ("E" if k in ("embed.weight", "pos") else
                         "F" if k.startswith("mid.ff.") else "R")
                self.assertIs(value, old[k] if group in key else new[k])
        with self.assertRaises(ValueError):
            mc.part("future_component.weight")

    def test_bpb_hits_and_override(self):
        ids = torch.randint(256, (19, 129))
        model = mc.te.Model(2000, 10).eval().requires_grad_(False)
        before = mc.te.model_hash(model)
        logits, ids_old = model(ids[:, :-1])
        logp = logits.double().softmax(-1).log2()
        answers = ids[:, 1:]
        expected = -logp.gather(-1, answers.unsqueeze(-1)).squeeze(-1).mean(1)
        raw = mc.measure(model, ids)
        self.assertTrue(torch.allclose(torch.tensor(raw["bpb"], dtype=torch.double), expected,
                                       rtol=0, atol=2e-6))
        self.assertEqual(raw["hits"], (logits.argmax(-1) == answers).sum(1).tolist())
        self.assertEqual(mc.measure(model, ids, ids_old), raw)
        alt = (ids_old + 1) % 200
        actual = mc.measure(model, ids, alt)
        self.assertNotEqual(actual, raw)
        self.assertEqual(actual["bpb"][:16], mc.measure(model, ids[:16], alt[:16])["bpb"])
        self.assertEqual(mc.te.model_hash(model), before)
        with self.assertRaises(ValueError):
            mc.measure(model, ids, ids_old[1:])

    def test_causal_cross(self):
        model = mc.te.Model(2000, 1).eval().requires_grad_(False)
        old = mc.te.Model(2000, 1, seed=11).state_dict()
        model.load_state_dict(mc.mix(old, model.state_dict(), "ER"))
        data = torch.arange(128).view(1, -1)
        a, r = model(data)
        data[:, 17:] += 1
        b, s = model(data)
        self.assertTrue(torch.equal(a[:, :17], b[:, :17]))
        self.assertTrue(torch.equal(r[:, :17], s[:, :17]))

    def test_unclipped_recovery(self):
        def losses(a, b):
            return {"A": {"bpb": a, "acc": .5}, "B": {"bpb": b, "acc": .5}}
        final, old = losses(4, 1), losses(2, 3)
        result = mc.rescored(losses(5, .5), final, old)
        self.assertEqual(result, {"gain": -1, "fraction": -.5, "cost": -.5})
        self.assertEqual(mc.rescored(losses(1, 2), final, old)["fraction"], 1.5)
        with self.assertRaises(ValueError):
            mc.check_endpoint(losses(4.01, 1), final)
        with self.assertRaises(ValueError):
            mc.check_endpoint(losses(4, math.nan), final)


if __name__ == "__main__":
    unittest.main()
