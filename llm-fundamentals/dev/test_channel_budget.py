import unittest

import torch

import channel_budget as budget


class BudgetTest(unittest.TestCase):
    def test_reference(self):
        prefix = torch.arange(16)[None]
        for width in [384, 512, 768, 1024]:
            with self.subTest(width=width):
                control = budget.initial(width, prefix)
                self.assertEqual(0, control['errors'])
                self.assertLess(control['fp64'], 1e-7)
                self.assertNotEqual(control['initial']['1461'], control['initial']['1462'])

    def test_damaged_head(self):
        model = budget.Dense(384)
        model.layers[1].qkv.register_forward_hook(lambda m, args, z: z.roll(192, -1))
        self.assertGreater(budget.reference(model, torch.arange(16)[None]), .01)

    def test_parameters(self):
        for width, expected in [(384, 7183104), (512, 12723200), (768, 28521984), (1024, 50612224)]:
            model = budget.Dense(width)
            self.assertEqual(expected, sum(p.numel() for p in model.parameters()))
            self.assertTrue(all(len(m.stages) == 1 and m.stages[0].weight.shape[0] == 1
                                for m in model.modules() if isinstance(m, budget.channel_model.Map)))

    def test_reject_shape(self):
        with self.assertRaises(ValueError):
            budget.Dense(390)


if __name__ == '__main__':
    unittest.main()
