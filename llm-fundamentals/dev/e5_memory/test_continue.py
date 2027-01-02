"""F643. Tiny synthetic CPU fixtures. No archive, checkpoint or training run."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import continue_fit as fit
from . import continue_model as model


class Continuation(unittest.TestCase):
    def test_kl(self):
        teacher = torch.tensor([[5., -3., 0.], [1., 3., -2.], [2., 2., 0.],
                                [-2., 2., 1.]], requires_grad=True)
        student = torch.tensor([[1., -1., 0.], [0., 2., 2.], [2., 2., 0.],
                                [1., 2., 3.]], requires_grad=True)
        t = teacher.detach().double().softmax(-1)
        s = student.detach().double().softmax(-1)
        for damage in (False, True):
            loss, signed, match = model.objective(student, teacher, damage)
            q = (t + t[[1, 0, 3, 2]])/2 if damage else t
            self.assertAlmostEqual(loss.item(), float((q*(q/s).log()).sum()/4), places=6)
            self.assertAlmostEqual(signed.item(), float((t*(t/s).log()).sum()/4), places=6)
            self.assertEqual(match.tolist(), [True, False, False, False])  # ties never match
            loss.backward()
            torch.testing.assert_close(student.grad, ((s-q)/4).float())
            self.assertIsNone(teacher.grad)
            student.grad = None
        self.assertGreater(model.loss_checks(teacher.detach())["reversed"], 0)
        with self.assertRaises(ValueError):
            model.objective(student[:3], teacher[:3])

    def test_balance_and_damage(self):
        group = torch.arange(8)[:, None]*4 + torch.tensor([0, 2, 1, 3])
        stream = group.flatten().repeat(fit.STEPS, 1)
        with patch.object(fit, "schedule", return_value=(stream, "synthetic")):
            _, roles, report = fit.requests()
            self.assertEqual(roles[0].tolist(), ([0]*4 + [1]*4)*4)
            self.assertTrue(torch.all(roles[1:] != roles[:-1]))
            self.assertEqual(report["coverage"]["by_role"], [32, 32])
            # Preserve the marginals but break an actor reversal by crossing two draws.
            stream[0, [1, 5]] = stream[0, [5, 1]]
            with self.assertRaises(ValueError):
                fit.requests()

    def test_qualification_and_failed_cells(self):
        gold = torch.tensor([[1, 2], [2, 1], [2, 1], [1, 2]]*4)
        empty = torch.tensor([-1, -1])
        ok, scores = model.qualify(gold, empty, gold)
        self.assertTrue(ok)
        self.assertEqual(scores["Text"]["panels"], 4)
        self.assertEqual(scores["Text"]["reversal_pairs"], 16)
        self.assertEqual(scores["ReverseText"]["rows"], 0)
        wrong = gold.clone()
        wrong[::2, 0] = -1
        ok, scores = model.qualify(wrong, empty, gold)
        self.assertFalse(ok)
        self.assertEqual(scores["Text"]["role"], [8, 16])

    def test_transcription_address(self):
        from . import continue_run as run
        rows = [dict(address={"Soft":9},pred={},top={})]
        def read(reader,rows,arm,embedding):
            row = rows[0]
            row["address"][arm] = row["address"]["Soft"]
            row["pred"][arm] = "Bob"
            row["top"][arm] = [4,2]
            del row["address"][arm]
            return 8
        with patch.object(run,"read",read):
            self.assertEqual(run.read_slots(None,rows,"Soft",None),8)
        self.assertEqual(rows,[dict(address={"Soft":9},pred={"Soft":"Bob"},top={"Soft":[4,2]})])

    def test_probe_axes(self):
        # False only for the second role on the first verb of each group.
        def forward(reader, net, arrays, ids, role):
            target = torch.tensor([[3., 0.]]*32)
            hit = (role == 0) | ((torch.arange(32) % 4) >= 2)
            return torch.where(hit[:, None], target, target.flip(1)), target

        with patch.object(model, "forward", forward):
            result = model.probe_scores(None, None, None, torch.arange(32), torch.zeros(32, 2))
            self.assertEqual(result["cells"], [[16, 16], [0, 16]])
            self.assertEqual(result["matches"], 48)
            self.assertEqual(result["panels"], 0)
            self.assertEqual(result["rows"], 48)

    def test_bfloat16_cache(self):
        class Fixture:
            class embed:
                weight = torch.zeros(1)
                def __new__(cls, ids):
                    return ids.unsqueeze(-1)

            @staticmethod
            def tokens(questions):
                return torch.tensor([[10, 11], [10, 12]])

        state = (torch.arange(64).reshape(4, 2, 8)*.1 - 2).bfloat16()
        arrays = [np.zeros((4, 768), np.float32), state.view(torch.uint16).numpy()]
        with patch.object(model, "N", 4), patch.object(model, "WIDTH", 8):
            with patch.object(np, "load", side_effect=arrays):
                _, cached, _ = model.read_arrays(Fixture(), Path("train"), Path("out"))
                self.assertTrue(torch.equal(cached, state))
            with patch.object(np, "load", side_effect=[arrays[0], arrays[1].astype(np.float32)]):
                with self.assertRaises(ValueError):
                    model.read_arrays(Fixture(), Path("train"), Path("out"))


if __name__ == "__main__":
    unittest.main()
