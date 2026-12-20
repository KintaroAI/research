"""Task 00219. Three disjoint views of Eight, each with a separate packed AdamW.

Run with --out to prepare the fixed partition. With no arguments run the
synthetic CUDA comparison against three independent dense models.
"""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

import fixed_mask as F
from fixed_mask import C, T
import learning_mask as M


ROUTES = ("court", "discs", "orbit")
MASK_HASH = "e329ea392028639c8844a7d5a2b4416f3a7f2356f170875ee79a0b7c14260a27"


def partition(total=F.TOTAL):
    if total <= 0 or total % 3:
        raise ValueError("Expected a positive multiple of three")
    order = np.random.default_rng(F.MASK_SEED).permutation(total).reshape(3, -1)
    ids = np.empty(total, dtype=np.uint8)
    ids[order] = np.arange(3, dtype=np.uint8)[:, None]
    return ids


def metadata(model, ids):
    names, params = zip(*model.named_parameters())
    total = sum(p.numel() for p in params)
    if total != F.TOTAL or ids.shape != (total,) or ids.dtype != np.uint8 or T.digest(ids) != MASK_HASH:
        raise ValueError("Unexpected model size or three-way partition")
    return dict(seed=F.MASK_SEED, names=list(names), shapes=[list(p.shape) for p in params],
                total=total, third=total//3, sha256=MASK_HASH)


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    ids = partition()
    meta = metadata(C.L.Model(C.MODEL), ids)
    with (out / "mask.bin").open("xb") as f:
        f.write(ids.tobytes())
    with (out / "mask.json").open("x") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    print(f"{meta['third']} coordinates per path, SHA-256 {meta['sha256']}")


def load_mask(out, model):
    ids = np.fromfile(out / "mask.bin", dtype=np.uint8)
    if json.loads((out / "mask.json").read_text()) != metadata(model, ids):
        raise ValueError("Partition metadata or parameter order mismatch")
    return ids, MASK_HASH


class Trainer(M.Trainer):
    """One working model, three packed parameter sets and three independent clocks."""

    def __init__(self, model, ids, graph=True):
        if (ids.dtype != np.uint8 or ids.ndim != 1 or not ids.size or ids.size % 3
                or not np.array_equal(np.bincount(ids), np.full(3, ids.size//3))):
            raise ValueError("Expected equal thirds with IDs 0, 1 and 2")
        # Initialize the shared workspace and path A, then split its complement
        # into B and C before any optimizer has run or any graph is captured.
        super().__init__(model, ids == 0, graph)
        self.halves[1:] = [F.Half(model, self.live, ids == i, graph) for i in (1, 2)]
        self.captures.append(None)
        self.outputs.append(None)
        self.warm.append(0)

    @torch.no_grad()
    def activate(self, which):
        if which not in (0, 1, 2):
            raise ValueError("Expected a single path")
        if self.active != which:
            group = self.halves[which]
            self.live.zero_()
            self.live.index_copy_(0, group.index, group.weight)
            self.active = which

    @torch.no_grad()
    def compare(self):
        self.active = None  # Always record all three activation copies in the graph.
        past = self.batch[:, :24].contiguous()
        target = self.batch[:, 24:].int()
        errors = []
        for i in range(3):
            self.activate(i)
            diff = self.model.dream(past, 8).int() - target
            errors.append(diff.square().sum((1, 2, 3), dtype=torch.int64))
        error = torch.stack(errors, 1)
        return error.argmin(1).to(torch.int8), error

    def assign(self, batch):
        result = super().assign(batch)
        # Python state is not replayed by CUDA. The last active view is now C.
        self.active = 2
        return result

    def learn(self, batch, choice):
        """Use the shared grouped updates with 2 always selecting C alone."""
        if choice.shape != (T.BATCH,) or choice.dtype != np.int8:
            raise ValueError("Expected eight int8 route IDs")
        key = choice.tobytes()
        if key not in self.groups:
            if choice.min() < 0 or choice.max() > 2:
                raise ValueError("Unknown route")
            # Populate the row cache before calling the two-path update loop,
            # whose default grouping would interpret an all-2 batch as joint.
            self.groups[key] = [(i, torch.as_tensor(np.flatnonzero(choice == i), device=batch.device))
                                for i in range(3) if np.any(choice == i)]
        super().learn(batch, choice)

    @torch.no_grad()
    def probe(self, batch):
        results = []
        for i in range(3):
            self.activate(i)
            results.append(F.digest(self.model.dream(batch, 16)))
        return results

    def write(self, run, tick, sha):
        for i, route in enumerate(ROUTES):
            self.activate(i)
            C.save(run / route / f"ckpt_{tick:08d}.pt",
                   dict(cfg=self.model.cfg, state=self.model.state_dict(), domain=route, mask_sha256=sha))


def parity(device="cuda"):
    """Compare raw selection, gradients' effect on weights, moments and all clocks."""
    from fixed_mask_parity import same
    from learning_mask_parity import check

    torch.manual_seed(219)
    rng = np.random.default_rng(219)
    graph = device == "cuda"

    def model():
        return C.L.Model(C.MODEL).to(device)

    ids = partition()
    tr = Trainer(model(), ids, graph)
    refs = []
    for i in range(3):
        dense = model()
        dense.load_state_dict(tr.model.state_dict())
        ref = C.Trainer(dense, "Long", graph=graph, halves=())
        keep = torch.as_tensor(ids == i, device=device)
        ref.average.live.masked_fill_(~keep, 0.)
        refs.append((ref, keep))

    # First restore while C has no optimizer state. Then exercise every
    # possible split and replay graphs for all 24 (route, batch size) pairs.
    splits = [(4, 4, 0)] * 8
    splits += [(a, b, 8-a-b) for a in range(9) for b in range(9-a)]
    splits += [tuple(np.roll([8-j, j, 0], i)) for j in range(5) for i in range(3)] * 7
    splits += [None] * 8
    reloads = (8, len(splits)-8)
    probe = torch.randint(256, (1, 24, 64, 64), device=device, dtype=torch.uint8)
    for tick, counts in enumerate(splits):
        if tick in reloads:
            if graph and tick == reloads[1] and len(tr.updates) != 24:
                raise RuntimeError("Missing update graphs")
            checkpoint = BytesIO()
            torch.save(tr.training(MASK_HASH), checkpoint)
            checkpoint.seek(0)
            tr = Trainer(model(), ids, graph)
            tr.restore(torch.load(checkpoint, weights_only=True), MASK_HASH)
            check(tr, refs)
            if tr.probe(probe) != [F.digest(ref.model.dream(probe, 16)) for ref, _ in refs]:
                raise RuntimeError("Changed forecast on reload")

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
        for i, (ref, keep) in enumerate(refs):
            rows = np.flatnonzero(routes == i)
            if len(rows):
                C.update(ref.model, ref.opts, batch[torch.as_tensor(rows, device=device)])
                ref.average.live.masked_fill_(~keep, 0.)
                ref.count += 1
        check(tr, refs)
    print(f"{len(splits)} batches and {tr.count} updates matched three independent models "
          "on selections, errors, weights, moments and clocks through two reloads.")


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
