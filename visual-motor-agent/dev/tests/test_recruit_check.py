"""Task 00219. Synthetic records and deliberate corruptions for the CPU audit."""
import copy
import json

import numpy as np
import pytest
import torch

import cadence_tape
import orbit
import recruit_check as A
import recruit_model
import recruit_plan


@pytest.mark.parametrize("seed", [1, 2])
def test_independent_inputs(seed):
    np.testing.assert_array_equal(A.schedule(seed), recruit_plan.visits(seed, False))
    np.testing.assert_array_equal(A.schedule(seed)[:120], recruit_plan.visits(seed, True))
    np.testing.assert_array_equal(A.C.replay(seed, 4050), cadence_tape.draws(seed, 4050))
    expected = orbit.tape(seed, 6000)
    for i in range(3):
        np.testing.assert_array_equal(A.orbit_block(seed, i), expected[2000*i:2000*(i+1)])


def test_partition_reconstruction(tmp_path):
    recruit_model.prepare(tmp_path)
    params = dict(A.C.L.Model(A.C.MODEL).named_parameters())
    sha, indices = A.partition(tmp_path, params)
    assert sha == recruit_model.MASK_HASH
    assert all(len(i) == 1371116 for i in indices)
    ids = np.fromfile(tmp_path / "mask.bin", np.uint8)
    a, b = (i[0] for i in indices[:2])
    ids[a], ids[b] = ids[b], ids[a]
    ids.tofile(tmp_path / "mask.bin")
    meta = tmp_path / "mask.json"
    meta.write_text(json.dumps(dict(A.C.read(meta), sha256=A.digest(ids))))
    with pytest.raises(ValueError, match="Wrong partition"):
        A.partition(tmp_path, params)


def test_hunger_tie_stop_expiry_and_withdrawal():
    raw = np.zeros((1500, 8), np.int8)
    raw[:, 1:] = [1, 2, 1, 2, 2, 0, 0]  # Replay never resets inactivity.
    raw[504, 0] = 1
    expected, action = A.guarantees(raw, limit=1120)
    assert not action[:500].any()
    assert expected[500:505, 0].tolist() == [1]*5
    assert action[500:505].tolist() == [1, 1, 1, 1, 2]
    assert expected[505:605, 0].tolist() == [2]*100
    assert action[505:605].sum() == 100 and action[605] == 0
    assert action[1119] == 1 and not action[1120:].any()
    np.testing.assert_array_equal(raw[:, 1:], expected[:, 1:])
    policy = recruit_plan.Hunger()
    for i, row in enumerate(raw[:1120]):
        choice, code = policy.choose(row)
        assert code == action[i] and np.array_equal(choice, expected[i])


def test_including_mixed_windows_and_ties():
    starts = np.array([[0, 1968, 1969, 1999, 2000, 3968, 3969, 4000]], dtype=np.int64)
    actual = np.array([[0, 0, 1, 1, 1, 1, 0, 0]], dtype=np.int8)
    events = dict(starts=starts.copy(), choice=actual, action=np.zeros(1, np.uint8))
    result = A.decisions(events, "Base", 1, starts)
    assert result["pure"].tolist() == [[True, True, False, False, True, True, False, True]]
    events["error"] = np.zeros((1, 8, 3), np.int64)
    events["error"][0, :2, 0] = 1
    result = A.decisions(events, "Known", 1, starts)
    assert result["raw"].tolist() == [[1, 1, 0, 0, 0, 0, 0, 0]] and result["ties"].all()
    with pytest.raises(ValueError, match="assignments"):
        A.decisions(events, "Plain", 1, starts)
    events["choice"] = result["raw"]
    A.decisions(events, "Plain", 1, starts)
    events["starts"][0, 1] += 1
    with pytest.raises(ValueError, match="origins"):
        A.decisions(events, "Plain", 1, starts)
    events["starts"] = starts
    events["error"][0, 0, 0] = 8*4096*255**2+1
    with pytest.raises(ValueError, match="errors"):
        A.decisions(events, "Plain", 1, starts)


def test_common_mapping_and_exact_threshold():
    correct = [[19, 0, 1], [0, 19, 1], [1, 0, 19]]
    swapped = [correct[1], correct[0], correct[2]]
    a, b = A.mappings(dict(newest=correct, replay=correct))
    assert a["pass"] and a["minimum"] == .95 and not b["pass"]
    a, b = A.mappings(dict(newest=swapped, replay=swapped))
    assert not a["pass"] and b["pass"] and b["mapping"] == "BAC"
    a, b = A.mappings(dict(newest=correct, replay=swapped))
    assert not a["pass"] and not b["pass"]


def signature(step):
    return dict(step=step, weight=f"{step:064x}", exp_avg="b"*64 if step else None,
                exp_avg_sq="c"*64 if step else None)


def boundaries(choice, before=None):
    first = 0 if before is None else A.BRANCH
    counts = [0]*3 if first == 0 else [h["step"] for h in before["halves"]]
    rows = []
    start = max(first, 31)
    for tick in range(first, start+len(choice)+1, A.BLOCK):
        if tick > first:
            portion = choice[max(0, tick-start-A.BLOCK):tick-start]
            for group in range(3):
                counts[group] += int((portion == group).any(1).sum())
        rows.append(dict(step=tick, updates=sum(counts), elapsed=tick-first,
                         halves=list(map(signature, counts)), forecasts=["a"*64]*3))
    return rows


def test_idle_and_restored_state():
    choice = np.tile(np.array([0, 1]*4, np.int8), (A.BRANCH-31, 1))
    rows = boundaries(choice)
    initial = ["0"*64]*3
    snapshots = A.check_boundaries(rows, choice, None, initial)
    assert snapshots[A.BRANCH]["updates"] == 2*(A.BRANCH-31)
    rows[4]["forecasts"][2] = "f"*64
    with pytest.raises(ValueError, match="Idle"):
        A.check_boundaries(rows, choice, None, initial)
    before = rows[-1]
    choice = np.full((A.END-A.BRANCH, 8), 2, np.int8)
    rows = boundaries(choice, before)
    A.check_boundaries(rows, choice, before, initial)
    rows[0]["halves"][1]["exp_avg"] = "d"*64
    with pytest.raises(ValueError, match="restoration"):
        A.check_boundaries(rows, choice, before, initial)
    rows[0]["halves"] = copy.deepcopy(before["halves"])
    rows[-1]["halves"][2]["step"] += 1
    with pytest.raises(ValueError, match="Clock"):
        A.check_boundaries(rows, choice, before, initial)


def test_full_branch_counts_and_first_natural_visit():
    starts = A.C.replay(2, A.END)[A.BRANCH-31:]
    raw = recruit_plan.labels(starts, 2, False)
    # Natural C falls short on the first visit. Begin by giving everything to A.
    raw[:4000, :] = 0
    raw[4000:4200, 0] = 0
    error = (raw[:, :, None] != np.arange(3)).astype(np.int64)
    choice, action = A.guarantees(raw, A.OFF-A.BRANCH)
    events = dict(starts=starts, error=error, choice=choice, action=action)
    data = A.decisions(events, "Hunger", 2, starts)
    before = dict(step=A.BRANCH, updates=2, halves=list(map(signature, [1, 1, 0])),
                  forecasts=["a"*64]*3)
    snapshots = A.check_boundaries(boundaries(choice, before), choice, before, None)
    report = A.summarize(data, snapshots, "Hunger", 2)
    json.dumps(report, allow_nan=False)
    assert report["first_orbit_visit"] == 2 and report["first_orbit_tick"] == 252000
    assert report["recruited"] and report["raw_recruited"]
    assert report["final"]["raw"] == report["final"]["actual"]
    assert report["final"]["mixed"]["newest"] == 6*31
    assert report["final"]["batches"] == 12000
    assert np.sum(report["full"]["forced"]) == (action == 1).sum() > 0
    assert np.sum(report["full"]["forced_pure"]) == ((action == 1) & data["pure"][:, 0]).sum()
    assert np.sum(report["final"]["forced"]) == 0
    assert report["visits"][0]["forced"][1][1] > 0  # Discs first on seed 2.
    assert report["visits"][2]["raw"]["newest"][2] == [169, 0, 1800]
    assert len(report["visits"]) == 50
    events["action"][500] = 0
    with pytest.raises(ValueError, match="actions"):
        A.decisions(events, "Hunger", 2, starts)


def test_saved_paths_optimizer_and_idle_group(tmp_path):
    params = {"p": torch.ones(3)}
    indices = [np.array([i]) for i in range(3)]
    hashes = []
    optimizers = []
    for i, name in enumerate(A.WORLD):
        folder = tmp_path / name
        folder.mkdir()
        path = folder / "ckpt_00240000.pt"
        state = dict(domain=name, state={"p": torch.eye(3)[i]}, mask_sha256="sha", cfg=A.C.MODEL)
        torch.save(state, path)
        w = A.digest(np.ones(1, np.float32))
        h = dict(step=int(i != 2), weight=w, exp_avg=None, exp_avg_sq=None)
        opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=.0003,
                                weight_decay=0., capturable=True, fused=True).state_dict()
        if i != 2:
            opt["state"][0] = dict(step=torch.tensor(1.), exp_avg=torch.ones(1), exp_avg_sq=torch.ones(1))
            h.update(exp_avg=w, exp_avg_sq=w)
        optimizers.append(opt)
        hashes.append(h)
    snapshots = {A.BRANCH: dict(halves=hashes, updates=2)}
    trained = dict(state=params, mask_sha256="sha", updates=2, routed=True, optimizers=optimizers)
    torch.save(trained, tmp_path / "training.pt")
    A.weights(tmp_path, snapshots, "sha", indices, params)
    optimizers[2]["state"][0] = optimizers[0]["state"][0]
    torch.save(trained, tmp_path / "training.pt")
    with pytest.raises(ValueError, match="Unused optimizer"):
        A.weights(tmp_path, snapshots, "sha", indices, params)
    state["state"]["p"][0] = 1.
    torch.save(state, path)
    with pytest.raises(ValueError, match="inactive coordinates"):
        A.weights(tmp_path, snapshots, "sha", indices, params)


def test_partial_cli_is_read_only(monkeypatch, tmp_path):
    def synthetic(out, tapes, seed, rules):
        return {f"{r}_s{seed}": dict(recruited=seed == 1 or r == "Known", raw_recruited=True)
                for r in rules}

    monkeypatch.setattr(A, "audit_seed", synthetic)
    args = ["--out", str(tmp_path), "--tapes", str(tmp_path)]
    A.main([*args, "--run", "Plain_s1"])
    assert not list(tmp_path.iterdir())
    A.main(args)
    result = A.C.read(tmp_path / "events.json")
    assert result["recruitment"] == dict(Plain=False, Hunger=False, Known=True)
    assert all(result["raw_recruitment"].values())
