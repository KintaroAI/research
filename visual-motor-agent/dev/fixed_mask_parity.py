"""Independent full-vector AdamW reference for the packed CUDA graph updates."""
import argparse
from io import BytesIO

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

import fixed_mask as M
from fixed_mask import C


def same(left, right):
    torch.testing.assert_close(left, right, rtol=0, atol=0)


def parity():
    torch.manual_seed(24)
    model, ref = [C.L.Model(C.MODEL).cuda() for _ in range(2)]
    ref.load_state_dict(model.state_dict())
    mask = M.partition(M.TOTAL)
    tr = M.Trainer(model, mask)
    active = torch.from_numpy(mask).cuda()
    base = C.Trainer(ref, "Long", halves=())
    # Two full-sized optimizers. Each sees every gradient and makes a dense
    # candidate step. Only the relevant part of that candidate survives.
    opts = [torch.optim.AdamW(ref.parameters(), lr=ref.cfg["lr"], weight_decay=0.,
                              capturable=True, fused=True) for _ in range(2)]
    sequence = [0]*8 + [1]*8 + [0, 1]*10
    for i, which in enumerate(sequence):
        batch = torch.randint(256, tr.batch.shape, device="cuda", dtype=torch.uint8)
        if not i:
            with torch.no_grad():
                def predict(m):
                    return m.paint(m.block_codes(m.codes(batch[:, :-8])))
                same(predict(tr.model), predict(ref))
        if i == 20:
            checkpoint = BytesIO()
            torch.save(tr.training(M.MASK_HASH), checkpoint)
            checkpoint.seek(0)
            tr = M.Trainer(C.L.Model(C.MODEL).cuda(), mask)
            tr.restore(torch.load(checkpoint, weights_only=True), M.MASK_HASH)
        inactive = tr.halves[1-which].signature()
        old = base.average.live.clone()
        losses = tr.step(batch, which)
        opt = opts[which]
        expected = C.update(ref, [opt], batch)
        keep = active if which == 0 else ~active
        base.average.live.copy_(torch.where(keep, base.average.live, old))
        same(losses, expected)
        same(tr.live, base.average.live)
        h = tr.halves[which]
        for name in ("exp_avg", "exp_avg_sq"):
            dense = torch.cat([opt.state[p][name].flatten() for p in ref.parameters()])
            same(h.opt.state[h.weight][name], dense[keep])
        if h.clock != sequence[:i+1].count(which) or inactive != tr.halves[1-which].signature():
            raise RuntimeError("Inactive weights, moments or clock changed")
    print("36 packed steps matched full candidate updates through switches, graph replay and reload.")
    # When the first mask includes every coordinate the result must match Ordinary.
    tr = M.Trainer(C.L.Model(C.MODEL).cuda(), np.ones(M.TOTAL, dtype=bool))
    ordinary = C.L.Model(C.MODEL).cuda()
    ordinary.load_state_dict(tr.model.state_dict())
    base = C.Trainer(ordinary, "Short", halves=())
    for _ in range(9):
        batch = torch.randint(256, tr.batch.shape, device="cuda", dtype=torch.uint8)
        same(tr.step(batch, 0), base.step(batch))
        same(tr.live, parameters_to_vector(ordinary.parameters()))
    print("All-active path matched Ordinary on nine steps.")


def routed_parity():
    """Compare with two independent dense models, explicitly zeroing forbidden weights."""
    torch.manual_seed(214)
    model = C.L.Model(C.MODEL).cuda()
    mask = M.partition(M.TOTAL)
    tr = M.RoutedTrainer(model, mask)
    refs = []
    for keep in (mask, ~mask):
        m = C.L.Model(C.MODEL).cuda()
        m.load_state_dict(model.state_dict())
        ref = C.Trainer(m, "Long", halves=())
        selected = torch.from_numpy(keep).cuda()
        ref.average.live.masked_fill_(~selected, 0.)
        refs.append((ref, selected))
    probe = torch.randint(256, (1, 24, 64, 64), device="cuda", dtype=torch.uint8)
    previous = tr.probe(probe)
    for i, which in enumerate([1]*8 + [0]*8 + [1, 0]*10):
        if i == 20:
            checkpoint = BytesIO()
            torch.save(tr.training(M.MASK_HASH), checkpoint)
            checkpoint.seek(0)
            tr = M.RoutedTrainer(C.L.Model(C.MODEL).cuda(), mask)
            tr.restore(torch.load(checkpoint, weights_only=True), M.MASK_HASH)
            if tr.probe(probe) != previous:
                raise RuntimeError("Forecast changed on restore")
        ref, keep = refs[which]
        frozen = tr.signature(1-which)
        tr.activate(which)
        same(tr.live, ref.average.live)
        batch = torch.randint(256, tr.batch.shape, device="cuda", dtype=torch.uint8)
        got = tr.step(batch, which)
        expected = C.update(ref.model, ref.opts, batch)
        ref.average.live.masked_fill_(~keep, 0.)
        same(got, expected)
        same(tr.live, ref.average.live)
        h = tr.halves[which]
        for name in ("exp_avg", "exp_avg_sq"):
            states = {p: o.state[p][name] for o in ref.opts for p in o.state}
            dense = torch.cat([states[p].flatten() for p in ref.model.parameters()])
            same(h.opt.state[h.weight][name], dense[keep])
        forecasts = tr.probe(probe)
        if forecasts[which] != M.digest(ref.model.dream(probe, 16)):
            raise RuntimeError("Forecast differs from the independent network")
        if forecasts[1-which] != previous[1-which] or tr.signature(1-which) != frozen:
            raise RuntimeError("Inactive forecast or state changed")
        previous = forecasts
    print("36 routed updates, moments and forecasts matched two independent zero-masked networks through reload.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routed", action="store_true")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.routed:
            routed_parity()
        else:
            parity()
