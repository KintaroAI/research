"""Task 00216. Check selection and grouped training against two independent dense models."""
from io import BytesIO

import numpy as np
import torch

import auto_mask
import learning_mask as M
from fixed_mask import C
from fixed_mask_parity import same


def check(tr, refs):
    if tr.count != sum(ref.count for ref, _ in refs):
        raise RuntimeError("Wrong total optimizer count")
    for h, (ref, keep) in zip(tr.halves, refs, strict=True):
        if h.clock != ref.count:
            raise RuntimeError("Wrong half clock")
        same(h.weight, ref.average.live[keep])
        state = h.opt.state.get(h.weight)
        if not ref.count:
            if state:
                raise RuntimeError("Unused half acquired optimizer state")
            continue
        if state["step"].item() != ref.count:
            raise RuntimeError("AdamW clock differs from the number of nonempty batches")
        dense = {p: s for opt in ref.opts for p, s in opt.state.items()}
        for name in ("exp_avg", "exp_avg_sq"):
            full = torch.cat([dense[p][name].flatten() for p in ref.model.parameters()])
            same(state[name], full[keep])
    if tr.active is not None:
        same(tr.live, refs[tr.active][0].average.live)


def parity(device="cuda"):
    torch.manual_seed(216)
    rng = np.random.default_rng(216)
    graph = device == "cuda"
    mask = M.F.partition(M.F.TOTAL)

    def model():
        return C.L.Model(C.MODEL).to(device)

    # A tie on every row, including when the selection graph is reused.
    zero = model()
    for p in zero.parameters():
        p.detach().zero_()
    tr = M.Trainer(zero, mask, graph=graph)
    shape = (8, 32, 64, 64)
    for _ in range(8):
        choice, errors = tr.assign(torch.randint(256, shape, device=device, dtype=torch.uint8))
        same(errors[:, 0], errors[:, 1])
        same(choice, torch.zeros_like(choice))
    del tr, zero, choice, errors

    initial = model()
    tr = M.Trainer(initial, mask, graph=graph)
    refs = []
    for keep in (mask, ~mask):
        m = model()
        m.load_state_dict(initial.state_dict())
        ref = C.Trainer(m, "Long", graph=graph, halves=())
        selected = torch.from_numpy(keep).to(device)
        ref.average.live.masked_fill_(~selected, 0.)
        refs.append((ref, selected))
    pair = [ref.model for ref, _ in refs]
    probe = torch.randint(256, (1, 24, 64, 64), device=device, dtype=torch.uint8)

    # Force all nine splits repeatedly with different row orders. Also train on
    # the actual automatic choices, including after restoring both optimizers.
    splits = [0] * 8 + [8] * 8 + list(range(9)) * 8 + [None] * 8 + ["both"] * 8
    for tick, n_a in enumerate(splits):
        if tick in (8, 88):
            checkpoint = BytesIO()
            torch.save(tr.training(M.F.MASK_HASH), checkpoint)
            checkpoint.seek(0)
            tr = M.Trainer(model(), mask, graph=graph)
            tr.restore(torch.load(checkpoint, weights_only=True), M.F.MASK_HASH)
            check(tr, refs)
            if tr.probe(probe) != [M.F.digest(m.dream(probe, 16)) for m in pair]:
                raise RuntimeError("Forecast differs from the independent network after reload")

        batch = torch.randint(256, shape, device=device, dtype=torch.uint8)
        if tick % 3 == 0:
            batch[6].copy_(batch[0])  # A replay draw may duplicate the newest row.
        expected, errors = auto_mask.select(pair, batch)
        choice, got = tr.assign(batch)
        same(got, errors)
        same(choice, expected)
        if n_a == "both":
            routes = np.full(8, 2, np.int8)
        else:
            routes = expected.cpu().numpy() if n_a is None else (rng.permutation(8) >= n_a).astype(np.int8)
        tr.learn(batch.clone(), routes.copy())
        for i, (ref, keep) in enumerate(refs):
            rows = np.arange(8) if n_a == "both" else np.flatnonzero(routes == i)
            if len(rows):
                subset = batch.index_select(0, torch.from_numpy(rows).to(device))
                C.update(ref.model, ref.opts, subset)
                ref.average.live.masked_fill_(~keep, 0.)
                ref.count += 1
        check(tr, refs)
    print(f"{len(splits)} batches and {tr.count} updates matched two independent masked models "
          "on choices, errors, weights, moments and clocks across all splits and two reloads.")


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        parity()
