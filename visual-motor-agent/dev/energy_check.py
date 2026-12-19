"""Task 00217. Reconstruct assignments on CPU from byte errors alone.

The independent reconstruction uses last-assigned indices and an expiration
index for a guarantee. No training policy, action log or world ID is an input.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import cadence_check as C
from cadence_check import require
import fixed_mask_check as F
import learning_mask as M
import learning_mask_check as K


ACTIONS = ("ordinary", "hunger", "surprise", "joint", "stop", "veto")
UNAIDED = 12000


def reconstruct(rule, error):
    require(rule in tuple("ABCDEF"), "Unknown energy rule")
    end = len(error) - UNAIDED
    require(end >= 0, "Incomplete unaided period")
    raw = error.argmin(2).astype(np.int8)
    choice = raw.copy()
    action = np.zeros(len(raw), np.uint8)
    bursts = dict(hunger=0, surprise=0)
    if rule == "C":
        choice[:min(end, 500)] = 2
        action[:min(end, 500)] = 3
        return raw, choice, action, bursts

    last = [-1, -1]
    expires = 0
    debt_a = debt_b = 0
    best = error[:, 0].min(1)
    for i in range(end):
        if rule in "ADE":
            choice[i] = error[i, :, 0] * (256 + debt_a) > error[i, :, 1] * (256 + debt_b)
        if rule != "A" and i >= expires:
            idle = int(last[1] < last[0])
            misses = i - last[idle] - 1
            if misses >= 500:
                reason = 1
            elif rule == "F" and misses >= 100 and 50 * best[i] > best[i-100:i].sum():
                reason = 2
            else:
                reason = 0
            if reason:
                if rule == "E" and np.count_nonzero(raw[i-100:i, 1:] == idle) >= 70:
                    action[i] = 5
                else:
                    bursts[ACTIONS[reason]] += 1
                    recipient, expires = idle, i + 100
        if i < expires:
            choice[i, 0] = recipient
            if raw[i, 0] == recipient:
                action[i] = 4
                expires = i + 1
            else:
                action[i] = reason
        last[choice[i, 0]] = i
        if rule in "ADE":
            net_b = 2 * np.count_nonzero(choice[i]) - 8
            debt_a = min(256, max(0, debt_a - net_b))
            debt_b = min(256, max(0, debt_b + net_b))
    return raw, choice, action, bursts


def exposure(choice, raw, error):
    """Count actual deliveries, counting a joint example once per path."""
    result = {}
    for name, cols in (("newest", slice(0, 1)), ("replay", slice(1, None))):
        c, r = choice[:, cols], raw[:, cols]
        result[name] = dict(n=c.size, a=int((c != 1).sum()), b=int((c != 0).sum()),
                            both=int((c == 2).sum()), raw_a=int((r == 0).sum()),
                            ties=int((error[:, cols, 0] == error[:, cols, 1]).sum()),
                            changed=int(((r != c) & (c != 2)).sum()))
    return result


def summarize(start, rule, seed, origins, error, choice, action):
    """Audit every assignment and intervention before introducing world labels."""
    steps = 24000 if start == "Warm" else 60000
    require(origins.dtype == np.int64, "Bad replay type")
    np.testing.assert_array_equal(origins, C.replay(seed, steps))
    require(error.dtype == np.int64 and error.shape == origins.shape + (2,)
            and error.min() >= 0 and error.max() <= 8 * 64**2 * 255**2, "Invalid pixel errors")
    require(choice.dtype == np.int8 and choice.shape == origins.shape, "Bad assignments")
    require(action.dtype == np.uint8 and action.shape == (len(origins),), "Bad interventions")
    raw, expected, codes, bursts = reconstruct(rule, error)
    np.testing.assert_array_equal(choice, expected, err_msg="Assignment differs from reconstructed policy")
    np.testing.assert_array_equal(action, codes, err_msg="Intervention differs from reconstructed policy")
    worlds = np.repeat(np.tile([seed-1, 2-seed], steps//4000), 2000)
    result = K.summarize(start, raw, error, origins, worlds[origins + 31])
    counts = dict(zip(ACTIONS, np.bincount(action, minlength=len(ACTIONS)).tolist(), strict=True))
    return dict(raw=result, actions=counts, bursts=bursts,
                before=exposure(choice[:-UNAIDED], raw[:-UNAIDED], error[:-UNAIDED]),
                after=exposure(choice[-UNAIDED:], raw[-UNAIDED:], error[-UNAIDED:]))


def clock_rows(choice):
    """K.check_states counts nonempty groups. A joint row activates both groups."""
    return np.concatenate([np.where(choice == 2, side, choice) for side in (0, 1)], axis=1)


def check(out, previous, tapes, run, params, mask):
    start, rule, seed = M.spec(run)
    ref, path = previous / f"Routed_s{seed}", out / run
    label, indices = mask
    steps = 24000 if start == "Warm" else 60000
    env = C.environments()
    config = dict(env=env["discs"], court=env["court"], model=C.MODEL,
                  online=dict(steps=steps, batch=8, watch=1))
    expected = dict(start=start, rule=rule, seed=seed, first=C.DOMAINS[seed-1], block=2000,
                    mask_sha256=label, views=list(C.DOMAINS), kind="latent", config=config)
    info = C.read(path / "info.json")
    np.testing.assert_equal({k: info.get(k) for k in expected}, expected, err_msg=run)
    require(info["stream_sha256"] == K.verify_stream(tapes, ref, start, seed, steps), "Interleaving mismatch")
    with np.load(path / "events.npz", allow_pickle=False) as data:
        origins, error, choice, action = (data[k] for k in ("starts", "error", "choice", "action"))
    require(F.digest(origins) == info["draws_sha256"], "Replay digest")
    result = summarize(start, rule, seed, origins, error, choice, action)
    updates = K.check_states(path, ref, start, clock_rows(choice), indices, params, label)
    return dict(updates=updates, **result)


def audit(out, previous, tapes, runs):
    require(runs and len(set(runs)) == len(runs), "Expected distinct runs")
    params = dict(C.L.Model(C.MODEL).named_parameters())
    mask = F.partition(out, params)
    require((previous / "mask.bin").read_bytes() == (out / "mask.bin").read_bytes(), "Different partition")
    rows = {}
    for name in runs:
        r = rows[name] = check(out, previous, tapes, name, params, mask)
        print(name, "updates", r["updates"], "actions", r["actions"], "specialized",
              r["raw"]["specialized"], "monopoly", r["raw"]["monopoly"], flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "tapes"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    args = parser.parse_args()
    results = dict(runs=audit(**vars(args)))
    (args.out / "events.json").write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")
