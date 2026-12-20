"""Task 00220. Synthetic CPU histories and deliberate corruptions of the reserve audit."""
import copy
import json

import numpy as np
import pytest
import torch

import spare_check as A
import spare_plan as P


def test_nearest_rank_counts_raw_wins_and_ties():
    rows = np.full((40000, 2), 100000, np.int64)
    rows[:19999, 0] = np.arange(19999)
    rows[19999:, 1] = np.arange(20001)
    rows[19998, 1] = 19998  # One tie goes to A.
    limits, counts = A.calibration(rows)
    assert limits == [18999, 19000] and counts == [19999, 20001]
    assert limits == P.thresholds(rows)
    with pytest.raises(ValueError, match="Empty"):
        A.calibration(np.zeros_like(rows))


def test_full_window_cooldown_early_stop_and_cutoff():
    high = np.ones(1700, bool)
    high[:17] = False
    raw = np.ones(len(high), np.int8)
    raw[64] = 2  # First eligible tick. Raw win consumes an opportunity.
    high[565] = False
    raw[565] = 2  # Simultaneous loss of surprise and C win.
    codes, starts = A.policy(high, raw, 1570)
    assert np.flatnonzero(starts).tolist() == [64, 564, 1064, 1564]
    assert codes[64] == 2 and codes[564:566].tolist() == [1, 3]
    assert (codes[1064:1164] == 1).all() and codes[1164] == 0
    assert (codes[1564:1570] == 1).all() and not codes[1570:].any()
    assert (codes == 1).sum() == 107
    policy = P.Novelty()
    for i in range(1570):
        _, code, opened = policy.choose(np.array([raw[i]]*8, np.int8), high[i])
        assert opened == starts[i] and code == codes[i]
    assert not A.policy(np.ones(63, bool), raw[:63], 63)[1].any()
    assert A.policy(np.ones(64, bool), raw[:64], 64)[1][-1]


def test_novelty_record_trace_across_switch_and_classes():
    high = np.zeros(3000, bool)
    high[1940:2040] = True
    high[2460:] = True
    raw = np.zeros((len(high), 8), np.int8)
    raw[2500, 0] = 2
    codes, starts = A.policy(high, raw[:, 0], len(high))
    world = np.zeros_like(raw)
    world[2000:] = 1
    pure = np.ones_like(raw, bool)
    pure[2000:2031] = False
    data = dict(surprise=high, raw=raw, action=codes, opportunity=starts, world=world, pure=pure)
    window = A.novelty(data, 240000, 243000)
    trace = A.opportunities(data)
    assert trace[0] == dict(start=241988, end=242041, world="court", pure=True, stop="lost_surprise",
                            n_forced=53, forced=[13, 40, 0], mixed=31)
    assert window["mixed"]["forced"] == 31
    assert window["orbit"]["n"] == 0 and window["orbit"]["rates"]["surprise"] is None
    assert window["familiar"]["forced"] == window["total"]["forced"]-31
    assert len(trace) == window["total"]["opportunity"]
    assert sum(t["n_forced"] for t in trace) == window["total"]["forced"]


def test_branch_replay_codes_and_final_recruitment():
    starts = A.C.replay(2, 340000)[240000-31:]
    world = P.labels(starts, 2, False)
    raw = world.copy()
    raw[:90, 0] = 0
    errors = 100*(raw[:, :, None] != np.arange(3)).astype(np.int64)
    errors[:, 0] += 21
    errors[90, 0] -= 1  # A tie at the threshold does not qualify.
    above = np.ones(len(starts), bool)
    above[90] = False
    action, opened = A.policy(above, raw[:, 0], 88000)
    assignment = raw.copy()
    assignment[action == 1, 0] = 2
    events = dict(starts=starts, choice=assignment, error=errors, opportunity=opened, action=action,
                  surprise=above)
    data = A.decisions(events, "Novel", 2, starts, [20, 20])
    assert not data["pure"][0, 0] and data["world"][0, 0] == 1
    assert data["surprise"][-12000:].all() and not data["opportunity"][-12000:].any()
    snapshots = {}
    for tick in range(240000, 340001, 2000):
        rows = assignment[:tick-240000]
        snapshots[tick] = dict(halves=[dict(step=int((rows == i).any(1).sum())) for i in range(3)])
    summary = A.summarize(data, snapshots, "Novel", 2)
    json.dumps(summary, allow_nan=False)
    assert summary["recruited"] and summary["first_orbit_visit"] == 1
    assert summary["official"]["minimum"] == 1.
    assert summary["lead"]["novelty"]["total"]["surprise"] == 3999
    assert summary["full"]["novelty"]["mixed"]["n"] == 50*31
    assert summary["full"]["novelty"]["orbit"]["n"] == 16*1969
    assert summary["final"]["novelty"]["total"]["forced"] == 0
    assert summary["enabled"]["novelty"]["total"]["forced"] == int((action == 1).sum())
    for name, idx in (("choice", (70, 1)), ("opportunity", 63), ("action", 64), ("surprise", -1)):
        changed = events[name].copy()
        changed[idx] ^= 1 if changed.dtype != bool else True
        with pytest.raises(ValueError, match=name):
            A.decisions({**events, name: changed}, "Novel", 2, starts, [20, 20])
    events.update(opportunity=np.zeros_like(opened), action=np.zeros_like(action))
    for rule, choice in (("Plain", raw), ("Known", world)):
        events["choice"] = choice
        A.decisions(events, rule, 2, starts, [20, 20])


def test_restored_clocks_and_probes():
    old = dict(step=240000, updates=5, halves=[dict(step=2), dict(step=3)], forecasts=["a"*64, "b"*64])
    blank = dict(step=0, weight="d"*64, exp_avg=None, exp_avg_sq=None)
    row = dict(old, elapsed=0., halves=[*copy.deepcopy(old["halves"]), blank],
               forecasts=[*old["forecasts"], "c"*64])
    A.restored(row, old, blank["weight"])
    row["halves"][0]["step"] += 1
    with pytest.raises(ValueError, match="pair"):
        A.restored(row, old, blank["weight"])
    row["halves"][0]["step"] -= 1
    row["forecasts"][1] = "f"*64
    with pytest.raises(ValueError, match="probe"):
        A.restored(row, old, blank["weight"])


def test_separate_storage_and_active_positions(tmp_path, monkeypatch):
    state = {"p": torch.tensor([2., 3., 4., 5.])}
    idx = [np.array([0, 2]), np.array([1, 3])]
    spare = torch.tensor([6., 7.])
    packed = [state["p"][idx[0]], state["p"][idx[1]], spare]
    halves = [dict(step=int(i < 2), weight=A.F.digest(v.numpy()), exp_avg=None, exp_avg_sq=None)
              for i, v in enumerate(packed)]
    row = dict(updates=2, halves=halves)
    optimizers = [dict(param_groups=[{}], state={}) for _ in range(3)]
    monkeypatch.setattr(A.F, "check_optimizer", lambda *args: None)
    training = dict(state=state, spare=spare, updates=2, mask_sha256=A.SHA, routed=True, optimizers=optimizers)
    torch.save(training, tmp_path / "training.pt")
    for i, name in enumerate(A.R.WORLD):
        path = tmp_path / name / "ckpt_00240000.pt"
        path.parent.mkdir()
        dense = torch.zeros(4)
        dense[idx[int(i == 1)]] = packed[i]
        view = dict(cfg=A.C.MODEL, domain=name, mask_sha256=A.SHA, state={"p": dense})
        torch.save(view, path)
    A.check_paths(tmp_path, {240000: row}, state, idx)
    dense[1] = 1.
    torch.save(view, path)
    with pytest.raises(ValueError, match="Inactive"):
        A.check_paths(tmp_path, {240000: row}, state, idx)
    training["spare"] = state["p"][:2]
    torch.save(training, tmp_path / "training.pt")
    with pytest.raises(ValueError, match="Shared"):
        A.check_training(tmp_path, row, state, idx)


def test_control_cli_and_read_only_check(tmp_path, monkeypatch):
    def runs(out, tapes, previous, seed, rules):
        return {f"{r}_s{seed}": dict(recruited=r == "Known", raw_recruited=seed == 1)
                for r in ("Base", *rules)}

    monkeypatch.setattr(A, "audit_seed", runs)
    args = ["--out", str(tmp_path), "--previous", str(tmp_path), "--tapes", str(tmp_path)]
    A.main([*args, "--run", "Base_s1"])
    assert not list(tmp_path.iterdir())
    A.main([*args, "--control-only"])
    controls = A.C.read(tmp_path / "events_control.json")
    assert len(controls["runs"]) == 4 and controls["recruitment"] == {"Known": True}
    assert not (tmp_path / "events.json").exists()
    A.main(args)
    full = A.C.read(tmp_path / "events.json")
    assert len(full["runs"]) == 8 and not any(full["raw_recruitment"].values())
