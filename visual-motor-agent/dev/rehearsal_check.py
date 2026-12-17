"""Recount the two-world scores and check replay, switch and source records."""
import hashlib
import json

import numpy as np
import torch

from long_clip_check import same_weights
import rehearsal as R
import rehearsal_eval as A
import worlds_check as C


def weights(path):
    return torch.load(path, weights_only=True, map_location="cpu")["state"]


def logs(run):
    return [json.loads(s) for s in (run / "metrics.jsonl").read_text().splitlines() if s.endswith("}")]


def check_life(run, seed, arm, reference, initial):
    info = json.loads((run / "info.json").read_text())
    assert info["seed"] == seed and info["arm"] == arm
    cfg = info["config"]
    assert cfg["env"] == R.worlds()["discs"] and cfg["court"] == R.worlds()["court"]
    expected = dict(R.L.DEFAULT, **R.T.MODEL)
    if arm == "Shared":
        expected["perturb"] = "mask"
    assert cfg["model"] == expected
    start = 120000 if arm in R.BRANCHES else 0
    final = 120000 if arm in R.ORDERS else 240000
    assert cfg["online"] == dict(steps=final, batch=8, watch=1)
    assert run.with_suffix(".status").read_text().strip() == "0"
    paths = {p.name for p in run.glob("ckpt_*.pt") if p.stat().st_size}
    assert paths == {"ckpt_final.pt"} | {f"ckpt_{i:08d}.pt" for i in range(start, final+1, 10000)}
    same_weights(run / "ckpt_final.pt", run / f"ckpt_{final:08d}.pt")
    torch.testing.assert_close(weights(run / f"ckpt_{start:08d}.pt"), initial, atol=0, rtol=0)
    rows = logs(run)
    np.testing.assert_array_equal([r["step"] for r in rows], np.arange(start+1000, final+1, 1000))
    active = ("court", "discs") if arm == "Shared" else (
        arm.lower() if not start else ("discs" if arm.startswith("Court") else "court"),)
    streams = json.loads((run / "streams.json").read_text())
    assert set(streams) == (set(active) if arm in R.ORDERS else {"court", "discs"})
    for d in streams:
        for key, value in reference[d].items():
            assert streams[d][key] == value, (run, d, key)
    for row in rows:
        t = (row["step"]-start)//len(active)
        for d in active:
            assert row[d]["ticks"] == t and row[d]["updates"] == max(0, t-31)
            assert np.isfinite(row[d]["losses"]).all()
    return info, streams, rows


def check_slots(run, rate, seed, record, rows):
    """Regenerate the exact replay substitutions independently from both seeds."""
    total = 119969 * 7
    count = total * rate // 100
    with np.load(run / "selection.npz") as f:
        schedule = f["starts"]
    assert schedule.shape == (119969, 7) and schedule.dtype == np.dtype("<i4")
    assert record["replaced"] == count == (schedule >= 0).sum()
    assert schedule.min() == -1 and schedule.max() < 119969
    assert record["selection"] == hashlib.sha256(schedule).hexdigest()
    slots = np.random.default_rng([seed, 201, 0]).permutation(total)[:count]
    starts = np.random.default_rng([seed, 201, 1]).integers(119969, size=count)
    np.testing.assert_array_equal(schedule.ravel()[slots], starts)
    running = np.cumsum((schedule >= 0).sum(1))
    for row in rows:
        assert row["replaced"] == running[row["step"] - 120000 - 32]


def training(args):
    for seed in (1, 2):
        mixed = args.mixed / f"Mixed_s{seed}"
        reference = json.loads((mixed / "streams.json").read_text())
        initial = weights(mixed / "ckpt_00000000.pt")
        indices = np.arange(119969)[:, None]
        starts = np.random.default_rng([seed, 0x147]).integers(indices+1, size=(119969, 7))
        replay = hashlib.sha256(np.c_[indices, starts].astype("<i8")).hexdigest()
        for record in reference.values():
            assert record["replay"] == replay and record["updates"] == 119969 and record["ticks"] == 120000
        if args.study == "shared":
            run = args.out / f"Shared_s{seed}"
            info, _, rows = check_life(run, seed, "Shared", reference, initial)
            for d in ("court", "discs"):
                single = A.source(args, d, "Mask", seed)
                meta = json.loads((single / "info.json").read_text())
                assert meta["seed"] == seed and meta["config"]["env"] == R.worlds()[d]
                assert meta["config"]["model"] == info["config"]["model"]
                torch.testing.assert_close(weights(single / "ckpt_00000000.pt"), initial, atol=0, rtol=0)
                # The single lives log interval means. Shared logs cumulative means.
                before = logs(single)[:120]
                n = np.arange(1000, 120001, 1000) - 1
                np.testing.assert_array_equal([r["step"] for r in before], n + 1)
                error = np.rint(np.asarray([r["pred_copy"] for r in before]) * np.diff(n, prepend=0))
                shared = np.array([r[d]["pred_copy"] for r in rows[1::2]])
                np.testing.assert_array_equal(error.cumsum(), np.rint(shared * n))
        else:
            for first in R.ORDERS:
                prefix = args.out / f"{first}_s{seed}"
                info, _, _ = check_life(prefix, seed, first, reference, initial)
                mark = R.digest(prefix / "switch.pt")
                assert mark == (prefix / "switch.sha256").read_text().strip()
                saved = torch.load(prefix / "switch.pt", weights_only=True, map_location="cpu")
                assert saved["info"] == info and saved["stream"] == reference[first.lower()]
                assert len(saved["optimizers"]) == 2
                for o in saved["optimizers"]:
                    assert o["state"] and all(m["step"].item() == 119969 for m in o["state"].values())
                torch.testing.assert_close(weights(prefix / "ckpt_final.pt"), saved["state"], atol=0, rtol=0)
                with np.load(prefix / "replay.npz") as f:
                    assert hashlib.sha256(f["frames"]).hexdigest() == saved["stream"]["frames"]
                for rate in (0, 1, 5, 10):
                    arm = first + str(rate)
                    run = args.out / f"{arm}_s{seed}"
                    meta, streams, rows = check_life(run, seed, arm, reference, saved["state"])
                    assert meta["prefix"] == prefix.name and meta["switch"] == mark and meta["percent"] == rate
                    active = "discs" if first == "Court" else "court"
                    check_slots(run, rate, seed, streams[active], rows)
        print("Verified observed images, initial weights, updates and replay for seed", seed)


def decision(a, b, n):
    # Compare integer counts with three percent of the available targets.
    gaps = (np.rint(a * n) - np.rint(b * n)).sum(axis=2)
    for sign, label in ((1, "ahead"), (-1, "behind")):
        if sum(all(sign * gaps[i] * 100 >= 3 * n[i].sum(axis=1)) for i in range(4)) >= 3:
            return label
    return "unresolved"


def recount(args):
    with np.load(args.out / "worlds.npz") as f:
        data = dict(f)
    np.testing.assert_array_equal(data["steps"], C.TIMES)
    np.testing.assert_array_equal(data["ticks"], C.HORIZONS)
    assert data["switch"] == 120000
    marks = A.marks(args.mixed)
    labels = json.loads((args.out / "decisions.json").read_text())
    count = 0
    for arm in A.GROUPS[args.study]:
        for domain in A.domains(arm):
            for j, seed in enumerate((1, 2)):
                for k, step in enumerate(A.steps(arm)):
                    for i, (path, expected) in enumerate(A.records(args.out, domain, arm, seed, step, marks)):
                        if not A.E.complete(path, expected):
                            raise ValueError(f"Damaged score at {path}")
                        with np.load(path.with_suffix(".npz")) as f:
                            raw = dict(f)
                        fields = C.measure(raw, *A.E.KINDS[domain])
                        for key, values in fields.items():
                            np.testing.assert_allclose(data[f"{domain}_{arm}_{key}"][i,j,k], values,
                                                       atol=1.e-12, rtol=0, err_msg=str(path))
                        count += 1
    expected = {f"{d} {l} minus {r} {key} +{tick}" for d, key in
                (("court","ball"), ("discs","food"), ("discs","centre"))
                for l, r in A.pairs(args.study, d) for tick in (8,16,32)}
    assert set(labels) == expected
    for name, result in labels.items():
        domain, left, _, right, field, tick = name.split()
        i = C.HORIZONS.index(int(tick[1:]))
        a = data[f"{domain}_{left}_{field}"][..., i]
        b = np.broadcast_to(data[f"{domain}_{right}_{field}"][..., i], a.shape)
        n = data[f"{domain}_{left}_n"][..., i]
        np.testing.assert_allclose(result["delta"], (a-b).mean(2), atol=1.e-12, rtol=0)
        np.testing.assert_allclose(result["mean"], (a-b).mean((0,2)), atol=1.e-12, rtol=0)
        assert result["verdict"] == decision(a, b, n)
        assert result["omissions"] == [decision(*(np.delete(t, k, axis=2) for t in (a,b,n))) for k in range(6)]
    assert count == (288 if args.study == "shared" else 784)
    print("Recounted", count, "records and", len(labels), "decisions with six omissions each")


if __name__ == "__main__":
    args = A.parser(__doc__).parse_args()
    training(args)
    recount(args)
