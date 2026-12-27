"""Recount the P3 and P5 amendments from saved decisions and forecasts."""

import json

import numpy as np


def links(folder):
    summary = json.loads((folder / "summary.json").read_text())
    evidence = json.loads((folder / "evidence.json").read_text())
    results = {k: summary[k] for k in ("original", "challenge", "robust")}
    solo, assisted = {}, {}
    for seed, run in summary["runs"].items():
        solo[seed], assisted[seed] = {}, {}
        parents = evidence[seed]["parents"]
        for task, counts in run["counts"].items():
            records = evidence[seed]["models"][task]
            for rows in records.values():
                for r in rows:
                    votes = r["trace"]
                    assert len(votes) == 128 and r["keep"] == (votes.count("+") - votes.count("-") >= 4)
            v = counts["visible"]
            wrong = v["accepted"] - v["kept_exact"]
            # Use all proposals, including the rejected ones, to check the ranking.
            exact = [r["pair"] == p for r, p in zip(records["visible"], parents, strict=True)]
            assert sum(exact) == v["forced_exact"]
            assert wrong == sum(r["keep"] and not ok for r, ok in zip(records["visible"], exact))
            assisted[seed][task] = dict(accepted=v["accepted"], wrong=wrong, forced_exact=sum(exact))

            if task in ("and", "common"):
                h = counts["hidden"]
                # Fallbacks cancel. Check the overall difference against retained rows alone.
                net = h["deployed"] - h["constant"]
                kept = [r for r in records["hidden"] if r["keep"]]
                assert len(kept) == h["accepted"]
                assert net == sum(r["hits"] - r["baseline"] for r in kept)
                trials = len(kept) * summary["test"]
                solo[seed][task] = dict(accepted=len(kept), trials=trials, net_hits=net,
                                        gain_pp=100 * net / trials if trials else None)
    return dict(results, solo=solo, assisted=assisted)


def motion(summary, data):
    probes = int((data["check_error"] <= 1).sum())
    assert probes == summary["isolated_hits"]
    results = dict(probe_hits=probes, passed=summary["passed"])
    if 100 * probes < 95 * summary["check"]:
        return results

    # Scenes 2j and 2j+1 swap windows. Requests 0 and 1 name distinct
    # targets in randomized order. Request 2 is the unscored midpoint.
    target = data["target"]
    scene = np.arange(len(target))[:, None]
    query = np.arange(2)
    assert np.array_equal(target[::2], 1 - target[1::2])
    assert np.all(target[:, 0] != target[:, 1])
    truth = data["actual"][scene, target]
    direct, match = data["Direct_xy"], data["Match_xy"][:, :2]
    direct_error = np.linalg.norm(direct - truth, axis=-1)
    hits = dict(Direct=direct_error <= 1, Match=np.linalg.norm(match - truth, axis=-1) <= 1,
                Lag=np.linalg.norm(data["Lag_xy"][:, :2] - truth, axis=-1) <= 1)
    weights = data["Match_gain"]
    preferred = weights[scene, query, target] > .5
    separation = np.linalg.norm(direct[:, 0] - direct[:, 1], axis=-1)
    pull = weights[scene, query, 1 - target] * separation[:, None]
    np.testing.assert_allclose(pull, np.linalg.norm(match - direct, axis=-1), atol=1e-12, rtol=0)
    eligible = (preferred & hits["Direct"]).all(axis=1)
    missed = eligible[:, None] & ~hits["Match"]
    guaranteed = missed & (pull > 1 + direct_error)

    solo, assisted = {}, {}
    for gap, rows in summary["rows"].items():
        select = np.repeat(data["gap"] == int(gap), 2)
        paired = {}
        for name, hit in hits.items():
            success = hit[select].all(axis=1)
            assert hit[select].sum() == rows[name]["hits"]
            assert success.sum() == rows[name]["both"]
            paired[name] = success.reshape(-1, 2).all(axis=1)
        if gap in ("60", "120"):
            learned = paired["Match"][paired["Direct"]]
            lag = paired["Lag"][paired["Direct"]]
            solo[gap] = dict(placements=len(learned), learned_only=int((learned & ~lag).sum()),
                             lag_only=int((lag & ~learned).sum()), both=int((learned & lag).sum()),
                             neither=int((~learned & ~lag).sum()))
        failures, forced = missed[select], guaranteed[select]
        assisted[gap] = dict(eligible_scenes=int(eligible[select].sum()),
                             missed_scenes=int(failures.any(axis=1).sum()),
                             missed_requests=int(failures.sum()), guaranteed_requests=int(forced.sum()),
                             missed_placements=int(failures.reshape(-1, 4).any(axis=1).sum()),
                             guaranteed_placements=int(forced.reshape(-1, 4).any(axis=1).sum()))
    return dict(results, solo=solo, assisted=assisted)


def analyze(root):
    summary = json.loads((root / "S34" / "summary.json").read_text())
    with np.load(root / "S34" / "evidence.npz") as data:
        return {"S32": links(root / "S32"), "S34": motion(summary, data)}
