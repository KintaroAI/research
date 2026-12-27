import unittest
import torch
from private_embedding import pp, te, SPECS


class TestEmbed(unittest.TestCase):
    def test_paired_tied(self):
        torch.set_num_threads(2)
        parent = te.Model(2000, 1).requires_grad_(False)
        weights = {}
        for (rank, tied), n in zip(SPECS.values(), [63840, 96608, 100320]):
            net = pp.fork(parent, rank, private_embed=tied)
            pp.check_parent(net, parent, tied)
            self.assertEqual(n, sum(p.numel() for p in pp.additional(net).values()))
            self.assertEqual(tied, net.embed.weight.requires_grad)
            if rank == 7:
                weights[tied] = te.model_hash(net)
            start = te.model_hash(parent)
            batch = torch.arange(64).view(2,32)
            opt = torch.optim.AdamW(pp.additional(net).values())
            te.train_step(net, opt, batch, 64)
            self.assertEqual(start, te.model_hash(parent))
            self.assertEqual(tied, not torch.equal(net.embed.weight, parent.embed.weight))
            rep = pp.restore(parent, rank, pp.additional(net), tied)
            self.assertEqual(te.model_hash(rep), te.model_hash(net))
        self.assertEqual(weights[False], weights[True])
