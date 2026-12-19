"""Check event order, mask identity and the link between packed state and dense weights."""
import json

import numpy as np
import pytest
import torch

import fixed_mask_check as V


def mask(out, params):
    size = sum(p.numel() for p in params.values())
    bits = np.zeros(size, dtype=bool)
    bits[np.random.default_rng(211).permutation(size)[:size//2]] = True
    raw = np.packbits(bits, bitorder="little").tobytes()
    meta = dict(seed=211, names=list(params), shapes=[list(p.shape) for p in params.values()],
                bitorder="little", sha256=V.digest(raw), total=size, half=size//2)
    (out / "mask.json").write_text(json.dumps(meta))
    (out / "mask.bin").write_bytes(raw)
    return bits


def test_partition_rejects_complement_and_nonzero_padding_even_with_new_hash(tmp_path):
    params = dict(torch.nn.Linear(3, 3).named_parameters())
    bits = mask(tmp_path, params)
    _, (a, b) = V.partition(tmp_path, params)
    np.testing.assert_array_equal(a, np.flatnonzero(bits))
    np.testing.assert_array_equal(b, np.flatnonzero(~bits))
    meta = V.C.read(tmp_path / "mask.json")
    for values, error in ((~bits, "fixed partition"), (np.append(bits, True), "padding")):
        raw = np.packbits(values, bitorder="little").tobytes()
        (tmp_path / "mask.bin").write_bytes(raw)
        (tmp_path / "mask.json").write_text(json.dumps(dict(meta, sha256=V.digest(raw))))
        with pytest.raises(ValueError, match=error):
            V.partition(tmp_path, params)


@pytest.mark.parametrize("arm,seed", [("Split", 1), ("Split", 2), ("Alternating", 1), ("Alternating", 2)])
def test_clock_counts_only_valid_active_updates(tmp_path, arm, seed):
    ticks, ordinary = V.C.events("Short", seed, np.zeros(120000, dtype=bool))
    events = ordinary.copy()
    events[:, 2] = events[:, 0] if arm == "Split" else np.arange(len(ticks)) % 2
    for h in (0, 1):
        take = events[:, 2] == h
        events[take, 3] = np.arange(1, 119970)
    log = []
    for t in range(1000, 240001, 1000):
        count = t-31 if t <= 2000 else t-62
        row = dict(step=t, updates=count, clocks=np.bincount(events[:count, 2], minlength=2).tolist(),
                   losses=[1., .5, 2.], time=t*.01, peak_bytes=10)
        log.append(json.dumps(row))
    (tmp_path / "metrics.jsonl").write_text("\n".join(log))
    path = tmp_path / "events.npy"
    np.save(path, events)
    clocks = V.history(tmp_path, arm, ticks, ordinary[:, :2])
    assert clocks[0].tolist() == [0, 0] and clocks[-1].tolist() == [119969, 119969]
    assert clocks[2].tolist() == [1969, 1969]
    first = [1969, 0] if seed == 1 else [0, 1969]
    assert clocks[1].tolist() == ([985, 984] if arm == "Alternating" else first)
    for column, error in ((1, "examples"), (2, "half"), (3, "clock")):
        bad = events.copy()
        bad[1969, column] += 1
        np.save(path, bad)
        with pytest.raises(AssertionError, match=error):
            V.history(tmp_path, arm, ticks, ordinary[:, :2])


def archive(run, model, label, indices):
    """Simulate 120 Split visits with small but distinct packed state vectors."""
    (run / "Live").mkdir()
    dense = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
    clocks, log = [], []
    steps = [0, 0]
    for t in range(0, 240001, 2000):
        if t:
            h = (t//2000-1) % 2
            steps[h] += 1969 if not steps[h] else 2000
            dense[indices[h]] += 1.
        clocks.append(steps.copy())
        halves, opts = [], []
        for idx, count in zip(indices, steps):
            half = dict(step=count, weight=V.digest(dense[idx].numpy()), exp_avg=None, exp_avg_sq=None)
            if count:
                m = dense[idx].clone()
                half.update(exp_avg=V.digest(m.numpy()), exp_avg_sq=V.digest(m.square().numpy()))
                state = dict(step=torch.tensor(float(count)), exp_avg=m, exp_avg_sq=m.square())
                group = dict(lr=.0003, betas=(.9, .999), eps=1e-8, weight_decay=0., amsgrad=False,
                             maximize=False, capturable=True, fused=True, params=[0])
                opts.append(dict(param_groups=[group], state={0: state}))
            halves.append(half)
        log.append(dict(step=t, updates=sum(steps), mask_sha256=label, halves=halves))
        if t in V.SAVES:
            state = dict(weight=dense[:9].reshape(3, 3), bias=dense[9:])
            torch.save(dict(state=state, cfg=model.cfg), run / "Live" / f"ckpt_{t:08d}.pt")
    torch.save(dict(state=state, updates=sum(steps), optimizers=opts, mask_sha256=label), run / "training.pt")
    return log, np.array(clocks)


def test_audit_matches_packed_moments_and_inactive_weights(tmp_path):
    model = torch.nn.Linear(3, 3)
    model.cfg = {"small": True}
    params = dict(model.named_parameters())
    mask(tmp_path, params)
    label, indices = V.partition(tmp_path, params)
    lines, clocks = archive(tmp_path, model, label, indices)

    def check():
        (tmp_path / "boundaries.jsonl").write_text("\n".join(map(json.dumps, lines)))
        return V.boundaries(tmp_path, label, clocks)

    snapshots = check()
    V.weights(tmp_path, model, label, indices, snapshots)
    for key in ("weight", "exp_avg", "exp_avg_sq"):
        idle = lines[2]["halves"][0]
        saved = idle[key]
        idle[key] = "f"*64
        with pytest.raises(ValueError, match="inactive state"):
            check()
        idle[key] = saved
    lines[3]["mask_sha256"] = "f"*64
    with pytest.raises(ValueError, match="mask"):
        check()
    path = tmp_path / "training.pt"
    data = torch.load(path, weights_only=True)
    data["optimizers"].reverse()
    torch.save(data, path)
    with pytest.raises(ValueError, match="exp_avg hash"):
        V.weights(tmp_path, model, label, indices, snapshots)
    data["optimizers"].reverse()
    data["state"]["bias"][0] += .1
    torch.save(data, path)
    with pytest.raises(ValueError, match="Live mismatch"):
        V.weights(tmp_path, model, label, indices, snapshots)
