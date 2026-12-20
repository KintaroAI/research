"""Task 00220. Preserve both vm-00203 specialists and add an independent spare.

--out prepares the original two-way mask. With no arguments compare the
three packed optimizers and their reloads against independent CUDA models.
"""
import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

import fixed_mask as F
from fixed_mask import C, MASK_HASH, load_mask, prepare
import learning_mask as M
import recruit_model as R
from recruit_model import ROUTES


class Trainer(R.Trainer):
    """Reuse three-way routing. A and C have the same indices and separate storage."""

    def __init__(self, model, mask, graph=True):
        if (mask.dtype != bool or mask.ndim != 1 or not mask.size or mask.sum()*2 != mask.size):
            raise ValueError("Expected a Boolean split into equal halves")
        # Build A and B exactly as in vm-00203. Capture C from the caller's
        # fresh initialization before loading the old pair into the workspace.
        M.Trainer.__init__(self, model, mask, graph)
        self.halves.append(F.Half(model, self.live, mask, graph))
        self.captures.append(None)
        self.outputs.append(None)
        self.warm.append(0)

    @torch.no_grad()
    def signature(self, which):
        """Check the workspace without switching paths. Initially it contains A and B."""
        if which not in (0, 1, 2):
            raise ValueError("Expected a single path")
        group = self.halves[which]
        state = group.opt.state.get(group.weight, {})
        if group.clock != (int(state["step"].item()) if state else 0):
            raise RuntimeError("Optimizer clock mismatch")
        # If C is active, A's coordinates contain C, and conversely.
        owner = (1 if which == 1 else 0) if self.active is None else self.active
        actual = self.live.index_select(0, group.index).view(torch.int32)
        expected = (self.halves[owner].weight.view(torch.int32) if (owner == 1) == (which == 1)
                    else torch.zeros_like(actual))
        if not torch.equal(actual, expected):
            raise RuntimeError("Packed weights disagree with the active path")
        return dict(step=group.clock, weight=F.digest(group.weight),
                    exp_avg=F.digest(state["exp_avg"]) if state else None,
                    exp_avg_sq=F.digest(state["exp_avg_sq"]) if state else None)

    @torch.no_grad()
    def training(self, sha):
        """Keep A and B in the original dense layout and C in its own packed vector."""
        data = F.Trainer.training(self, sha)
        both = torch.empty_like(self.live)
        for h in self.halves[:2]:
            both.index_copy_(0, h.index, h.weight)
        offset = 0
        for name, p in self.model.named_parameters():
            data["state"][name] = both[offset:offset+p.numel()].view_as(p)
            offset += p.numel()
        return dict(data, routed=True, spare=self.halves[2].weight.detach().clone())

    def restore_pair(self, data, sha):
        """Append the still-idle random C to a two-optimizer vm-00203 checkpoint."""
        if "spare" in data or len(data["optimizers"]) != 2:
            raise ValueError("Expected an original pair")
        spare = self.halves[2]
        self.restore(dict(data, spare=spare.weight.detach().clone(),
                          optimizers=[*data["optimizers"], spare.opt.state_dict()]), sha)

    @torch.no_grad()
    def restore(self, data, sha):
        spare = data.get("spare")
        weight = self.halves[2].weight
        if (not isinstance(spare, torch.Tensor) or spare.shape != weight.shape or spare.dtype != weight.dtype
                or not torch.isfinite(spare).all() or len(data["optimizers"]) != 3):
            raise ValueError("Expected a packed spare and three optimizers")
        # The inherited loader restores every optimizer and gathers weights
        # from the combined A/B state. Replace its duplicate A with the real C.
        super().restore(data, sha)
        weight.copy_(spare)


def parity(device="cuda"):
    """Exercise the original pair, idle and trained C reloads, and every group size."""
    from fixed_mask_parity import same
    from learning_mask_parity import check

    graph = device == "cuda"
    rng = np.random.default_rng(220)

    def model():
        return C.L.Model(C.MODEL).to(device)

    def saved(tr):
        buf = BytesIO()
        torch.save(tr.training(MASK_HASH), buf)
        buf.seek(0)
        return torch.load(buf, weights_only=True)

    torch.manual_seed(1)
    original = model()
    mask = F.partition(sum(p.numel() for p in original.parameters()))
    pair = M.Trainer(original, mask, graph)
    torch.manual_seed(220001)
    tr = Trainer(model(), mask, graph)
    refs = []
    for i, keep in enumerate((mask, ~mask, mask)):
        dense = model()
        dense.load_state_dict((original if i < 2 else tr.model).state_dict())
        ref = C.Trainer(dense, "Long", graph=graph, halves=())
        keep = torch.as_tensor(keep, device=device)
        ref.average.live.masked_fill_(~keep, 0.)
        refs.append((ref, keep))

    def advance(batch, routes):
        for i, (ref, keep) in enumerate(refs):
            rows = np.flatnonzero(routes == i)
            if len(rows):
                C.update(ref.model, ref.opts, batch[torch.as_tensor(rows, device=device)])
                ref.average.live.masked_fill_(~keep, 0.)
                ref.count += 1

    probe = torch.randint(256, (1, 24, 64, 64), device=device, dtype=torch.uint8)

    def verify():
        check(tr, refs)
        if tr.probe(probe) != [F.digest(ref.model.dream(probe, 16)) for ref, _ in refs]:
            raise RuntimeError("Forecast differs after reload")

    for _ in range(8):
        batch = torch.randint(256, tr.batch.shape, device=device, dtype=torch.uint8)
        routes = (rng.permutation(8) >= 4).astype(np.int8)
        pair.learn(batch, routes)
        advance(batch, routes)
    tr.restore_pair(saved(pair), MASK_HASH)
    verify()
    del pair, original

    # Reload with C idle, cover every split including an all-C batch, replay
    # all 24 update graphs, then reload all three trained optimizers.
    splits = [(a, b, 8-a-b) for a in range(9) for b in range(9-a)]
    splits += [tuple(np.roll([8-j, j, 0], i)) for j in range(5) for i in range(3)] * 7
    splits += [None] * 8
    for tick, counts in enumerate(splits):
        if tick in (0, len(splits)-8):
            if graph and tick and len(tr.updates) != 24:
                raise RuntimeError("Missing update graphs")
            state = saved(tr)
            tr = Trainer(model(), mask, graph)
            tr.restore(state, MASK_HASH)
            verify()
        batch = torch.randint(256, tr.batch.shape, device=device, dtype=torch.uint8)
        if tick % 3 == 0:
            batch[7].copy_(batch[0])
        raw, error = tr.assign(batch)
        with torch.no_grad():
            observed = batch[:, -8:].long()
            predictions = [ref.model.dream(batch[:, :-8].contiguous(), 8) for ref, _ in refs]
            expected = torch.stack([(p - observed).square().flatten(1).sum(1) for p in predictions], 1)
        same(error, expected)
        same(raw, expected.min(1).indices.to(torch.int8))
        routes = (raw.cpu().numpy() if counts is None else
                  rng.permutation(np.repeat(np.arange(3, dtype=np.int8), counts)))
        tr.learn(batch, routes)
        advance(batch, routes)
        check(tr, refs)
    print(f"{8+len(splits)} batches and {tr.count} updates matched three independent models "
          "on selections, errors, weights, moments and clocks through pair and spare reloads.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.out is not None:
        prepare(args.out)
    else:
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            parity()
