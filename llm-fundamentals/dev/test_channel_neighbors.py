import unittest
import torch
import channel_neighbors as c


class Tests(unittest.TestCase):
    @torch.inference_mode()
    def test_short(self):
        torch.manual_seed(172)
        x = torch.randint(256,(1,16))
        for model in [c.prev.transfer.channel_budget.Dense(w) for w in (512,768,1024)]+[
                     c.prev.transfer.channel_groups.Reader('Cycle256',2048)]:
            model = model.double().eval()
            kv = c.prev.channel_kv.Cache(model,capacity=16)
            a,b = kv.prefill(x[:,:15]),kv.decode(x[:,15:])
            torch.testing.assert_close(a,model(x[:,:15],last=True),rtol=1e-9,atol=1e-9)
            torch.testing.assert_close(b,model(x,last=True),rtol=1e-9,atol=1e-9)

    def test_split(self):
        rows = [dict(times={key:{op:[1.]*5 for op in c.prev.OPS} for key in c.ORDER}) for _ in range(8)]
        for s in c.SEEDS:
            for r in rows:
                r['times'][f'Dense768-{s}']['decode'] = [2.]*5
            expected = 'faster' if s == 1462 else 'unresolved'
            self.assertEqual(c.comparison(rows)['decision'],expected)
        for r in rows[:2]:
            r['times']['Dense768-1461']['decode'] = [.9]*5
        self.assertEqual(c.comparison(rows)['decision'],'unresolved')


if __name__ == '__main__':
    unittest.main()
