"""Task 00184. Verify domain exposures and independently recount each position decision."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import latent_wm as L
import long_clip_check as C
import wm_measures as W

TIMES = np.arange(140000, 240001, 20000)
HORIZONS = (8, 16, 32, 64, 100)


def training(out, discs):
    cfg = Path(__file__).parent / "configs"
    worlds = {k: json.loads((cfg / f"W1_{name}.json").read_text())["env"]
              for k, name in (("court","breakout"), ("env","discs"))}
    worlds["env"]["renew"] = 500
    for seed in (1, 2):
        saved = torch.load(discs / f"Four_s{seed}/ckpt_00000000.pt", weights_only=True, map_location="cpu")
        starts = np.arange(120000-31)[:, None]
        extra = np.random.default_rng([seed, 0x147]).integers(starts+1, size=(len(starts), 7))
        digest = hashlib.sha256(np.c_[starts, extra].astype("<i8")).hexdigest()
        streams = None
        for arm in ("Mixed", "Sequence"):
            run = out / f"{arm}_s{seed}"
            assert run.with_suffix(".status").read_text().strip() == "0"
            info = json.loads((run / "info.json").read_text())
            assert info["schedule"] == arm.lower() and info["seed"] == seed
            for key, val in worlds.items():
                np.testing.assert_equal(info["config"][key], val)
            np.testing.assert_equal(info["config"]["model"], dict(saved["cfg"], two_blocks=0))
            torch.testing.assert_close(L.load(run / "ckpt_00000000.pt").state_dict(), saved["state"], rtol=0, atol=0)
            C.same_weights(run / "ckpt_final.pt", run / "ckpt_00240000.pt")
            assert {p.name for p in run.glob("ckpt_*.pt")} == {"ckpt_final.pt"} | {
                f"ckpt_{i:08d}.pt" for i in range(0, 240001, 10000)}
            now = json.loads((run / "streams.json").read_text())
            if streams is not None:
                np.testing.assert_equal(now, streams)
            streams = now
            assert now["court"]["frames"] != now["discs"]["frames"]
            for record in now.values():
                assert record["replay"] == digest
                assert record["ticks"] == 120000 and record["updates"] == 119969
            rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
            assert len(rows) == 240
            for i, row in enumerate(rows, 1):
                step = i*1000
                court = step//2 if arm=="Mixed" else min(120000, step)
                assert row["step"] == step
                for key, exposure in (("court", court), ("discs", step-court)):
                    assert row[key]["ticks"] == exposure
                    assert row[key]["updates"] == max(0, exposure-31)
                    assert np.isfinite(row[key]["losses"]).all()
        print("Checked global and domain times, matched input streams, initial weights and replay", seed, digest)


def verdict(delta):
    for sign, text in ((1, "ahead"), (-1, "behind")):
        if sum(min(row * sign) >= .03 for row in delta) >= 3:
            return text
    return "unresolved"


def measure(a, first, second):
    scores = W.hold_summary(a["dist"], a["found"], a["kinds"])
    selected = a["kinds"] == first
    n = np.isfinite(a["dist"][selected]).sum(axis=(0, 1))
    result = {first: scores[first]["held"], second: scores[second]["held"],
              "lost": scores[first]["lost"], "second_lost": scores[second]["lost"],
              "n": n, "rmse": [W.rmse(err, 256*4096) for err in a["sq"].T]}
    if first == "food":
        result["centre"] = W.hold_summary(a["cdist"], a["cfound"], a["kinds"])["food"]["held"]
    return result


def recount(out):
    with np.load(out / "worlds.npz") as f:
        summary = dict(f)
    np.testing.assert_equal(summary["ticks"], HORIZONS)
    np.testing.assert_equal(summary["steps"], TIMES)
    np.testing.assert_equal(summary["separate_steps"], TIMES//2)
    decisions = json.loads((out / "decisions.json").read_text())
    for domain, first, second in (("discs", "food", "poison"), ("court", "ball", "paddle")):
        for arm in ("Mixed", "Sequence", "Separate"):
            for i, name in enumerate(C.EXAMS):
                for j in range(2):
                    for k, t in enumerate(TIMES):
                        step = t//2 if arm == "Separate" else t
                        path = out / "exams" / domain / name / f"{arm}_s{j+1}_{step}.npz"
                        with np.load(path) as f:
                            a = dict(f)
                        np.testing.assert_array_equal(a["ticks"], HORIZONS)
                        for key, values in measure(a, first, second).items():
                            observed = summary[f"{domain}_{arm}_{key}"][i, j, k]
                            np.testing.assert_allclose(observed, values, rtol=0, atol=1e-12, err_msg=f"{path} {key}")
    expected = {f"{domain} Mixed minus {other} {field} +{h}"
                for domain, field in (("discs","food"), ("discs","centre"), ("court","ball"))
                for h in (8, 16) for other in ("Separate", "Sequence")}
    expected |= {f"court Sequence minus Pre ball +{h}" for h in (8, 16)}
    assert set(decisions) == expected
    for label, result in decisions.items():
        domain, left, _, right, field, horizon = label.split()
        i = HORIZONS.index(int(horizon[1:]))
        a = summary[f"{domain}_{left}_{field}"][..., i]
        if right == "Pre":
            b = summary[f"{domain}_Separate_{field}"][:, :, -1:, i]
        else:
            b = summary[f"{domain}_{right}_{field}"][..., i]
        delta = (a-b).mean(2)
        drops = [verdict(np.delete(a-b, k, 2).mean(2)) for k in range(6)]
        np.testing.assert_equal(result["verdict"], verdict(delta))
        np.testing.assert_equal(result["omissions"], drops)
        np.testing.assert_allclose(result["delta"], delta, rtol=0, atol=1e-12)
        np.testing.assert_allclose(result["mean"], delta.mean(0), rtol=0, atol=1e-12)
    print("Recounted 288 records and", len(decisions), "paired comparisons")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--discs", type=Path, required=True)
    args = p.parse_args()
    training(args.out, args.discs)
    recount(args.out)
