"""CPU checks with synthetic streams. Never open a training run."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import shift_check as C
import switch_check as A


def stream(folder, directions, interleave=False):
    episodes = []
    for i, direction in enumerate(directions):
        board = np.random.default_rng([241, 1, i]).permutation(16).astype(np.uint8)
        sign = 1 if direction == "R" else -1
        pages = np.stack([np.roll(board, j*sign) for j in range(16)])
        episodes.append(pages[(np.arange(500)//7) % 16])
    hashes = np.array([list(hashlib.sha256(x).digest()) for x in episodes], np.uint8)
    starts = np.flatnonzero(np.arange(len(directions)*500) % 500 <= 468)
    if interleave:
        starts = starts.reshape(-1, 2, 469).transpose(0, 2, 1).ravel()
    losses = np.arange(starts.size*2, dtype=np.float32).reshape(-1, 2)
    trace = dict(starts=starts, losses=losses, sha256=hashes)
    np.savez(folder / "training.npz", **trace)
    return np.stack(episodes), trace


def test_direction_and_episode_checks_include_extensions(tmp_path):
    directions = "LR"*102+"RL"
    saves = [0, 500, 102000, 103000]
    frames, trace = stream(tmp_path, directions)
    prefixes, probes = A.training(tmp_path, directions, saves)
    for tick in saves:
        i = tick//500
        assert prefixes[tick] == hashlib.sha256(frames[:i]).hexdigest()
        if tick < saves[-1]:
            np.testing.assert_array_equal(probes[tick][0], frames[i, :32])
            np.testing.assert_array_equal(probes[tick][1], trace["losses"][469*i])
    with pytest.raises(ValueError, match="episode 204"):
        A.training(tmp_path, directions[:-2]+"LL", saves)
    trace["losses"][0, 1] = np.nan
    np.savez(tmp_path / "training.npz", **trace)
    with pytest.raises(ValueError, match="loss"):
        A.training(tmp_path, directions, saves)
    trace["starts"][469] -= 1
    np.savez(tmp_path / "training.npz", **trace)
    with pytest.raises(AssertionError):
        A.training(tmp_path, directions, saves)


@pytest.mark.parametrize("directions,saves", [
    ("RX", (0, 500, 1000)), ("RR", (0, 500, 1000)), ("LR", (0, 1000)),
    ("RL", (0, 501, 1000)), ("RL", (0, 500, 500, 1000)), ("RLL", (0, 500, 1000)),
])
def test_bad_schedules(directions, saves):
    with pytest.raises(ValueError):
        A.schedule(directions, saves)


@pytest.mark.parametrize("directions,saves", [
    ("LRLR", (0, 1000, 2000)), ("RLLR", (0, 1000, 2000)),
    ("RLR", (0, 1000, 1500)), ("RLRL", (0, 500, 2000)),
])
def test_interleaving_requires_complete_right_left_pairs(directions, saves):
    A.schedule(directions, saves)
    with pytest.raises(ValueError, match="complete RL pairs"):
        A.schedule(directions, saves, interleave=True)


def test_interleaved_training_rejects_swapped_or_blocked_updates(tmp_path):
    directions, saves = "RLRLRL", (0, 1000, 3000)
    _, trace = stream(tmp_path, directions, interleave=True)
    starts = trace["starts"]
    assert starts[:4].tolist() == [0, 500, 1, 501]
    assert starts[936:940].tolist() == [468, 968, 1000, 1500]
    A.training(tmp_path, directions, saves, interleave=True)
    with pytest.raises(AssertionError):
        A.training(tmp_path, directions, saves)
    starts[[940, 941]] = starts[[941, 940]]
    np.savez(tmp_path / "training.npz", **trace)
    with pytest.raises(AssertionError):
        A.training(tmp_path, directions, saves, interleave=True)
    stream(tmp_path, directions)
    with pytest.raises(AssertionError):
        A.training(tmp_path, directions, saves, interleave=True)


@pytest.mark.parametrize("interleave", [False, True])
@pytest.mark.parametrize("memory", [False, True])
def test_training_rejects_metadata_and_clock_drift(tmp_path, monkeypatch, interleave, memory):
    episodes = 2 if interleave else 1
    directions, saves = "RL"*episodes, [0, 500*episodes, 1000*episodes]
    frames, trace = stream(tmp_path, directions, interleave)
    model = SimpleNamespace(cfg={"tiny": True}, predictor=torch.nn.Linear(2, 1))
    monkeypatch.setattr(C.F, "PARAMETERS", 3)
    monkeypatch.setattr(C.F, "INITIAL", C.F.digest(np.zeros(3, np.float32)))
    called = []

    def replay(net, mode, observed, loss):
        i = len(called)
        np.testing.assert_array_equal(observed, frames[i*episodes, :32])
        np.testing.assert_array_equal(loss, trace["losses"][i*episodes*469])
        assert mode == "Pixels" and net.predictor.weight.eq(i).all()
        called.append(i)

    monkeypatch.setattr(C, "loss_probe", replay)
    info = dict(name="Test", seed=1, mode="Pixels", directions=directions, saves=saves,
                model=model.cfg, prior_updates=0, tests=["right", "left"], lr=3.e-5,
                base_sha256=C.F.SHA256, initial_sha256=C.F.INITIAL)
    if interleave:
        info["interleave"] = True
    if memory:
        info["memory"] = dict(slow=3000, decay=1000)
    (tmp_path / "info.json").write_text(json.dumps(info))
    for i, tick in enumerate(saves):
        state = dict(seed=1, mode="Pixels", tick=tick, updates=i*episodes*469, base_sha256=C.F.SHA256,
                     weights=torch.full((3,), float(i)), moments=torch.full((2, 3), float(i)),
                     input_sha256=hashlib.sha256(frames[:i*episodes]).hexdigest())
        torch.save(state, tmp_path / f"{tick}.pt")
        if memory:
            torch.save(state["weights"].double()/4, tmp_path / f"slow_{tick}.pt")
    A.run(tmp_path, model, directions, saves, interleave, memory)
    assert called == [0, 1]
    with pytest.raises(ValueError, match="interleave"):
        A.run(tmp_path, model, directions, saves, not interleave, memory)
    with pytest.raises(ValueError, match="memory"):
        A.run(tmp_path, model, directions, saves, interleave, not memory)
    with pytest.raises(ValueError, match="directions"):
        A.run(tmp_path, model, "LR", saves, interleave, memory)
    called.clear()
    state["updates"] = 469
    torch.save(state, tmp_path / f"{saves[-1]}.pt")
    with pytest.raises(ValueError, match="clock"):
        A.run(tmp_path, model, directions, saves, interleave, memory)
    if memory:
        (tmp_path / "slow_0.pt").unlink()
        with pytest.raises(ValueError, match="slow checkpoints"):
            A.run(tmp_path, model, directions, saves, interleave, memory)
        info["memory"]["decay"] = 999
        (tmp_path / "info.json").write_text(json.dumps(info))
        with pytest.raises(ValueError, match="memory"):
            A.run(tmp_path, model, directions, saves, interleave, memory)


def test_memory_identity_precision_movement_and_norms(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(C.F, "PARAMETERS", 2)
    start = torch.tensor([1., 0.])
    torch.save(start.double(), tmp_path / "slow_0.pt")
    previous = A.memory_checkpoint(tmp_path, 0, start, None).clone()
    assert "Memory 0 slow_l2 1.0 fast_l2 0.0" in capsys.readouterr().out
    # A sub-float32 mismatch must fail even though casting S to W's dtype would hide it.
    torch.save(start.double()+torch.tensor([1.e-12, 0.]), tmp_path / "slow_0.pt")
    with pytest.raises(ValueError, match="start"):
        A.memory_checkpoint(tmp_path, 0, start, None)
    live = torch.tensor([8., 4.])
    path = tmp_path / "slow_500.pt"
    for bad, error in [(live, "Invalid"), (live.double()[None], "Invalid"),
                       (live.double(), "vanished"), (previous, "move"),
                       (torch.tensor([float("nan"), 0.], dtype=torch.double), "Non-finite"),
                       (torch.full((2,), 1.e300, dtype=torch.double), "Non-finite")]:
        torch.save(bad, path)
        with pytest.raises(ValueError, match=error):
            A.memory_checkpoint(tmp_path, 500, live, previous)
    torch.save(torch.tensor([3., 4.], dtype=torch.float64), path)
    A.memory_checkpoint(tmp_path, 500, live, previous)
    assert "Memory 500 slow_l2 5.0 fast_l2 5.0" in capsys.readouterr().out


def test_common_answer_vs_joint_success_and_legibility():
    r = np.arange(16)
    l = np.roll(r, 2)
    x = np.stack([r, r, l, l])
    y = np.stack([l, r, l, r])
    clear = np.ones_like(x, bool)
    clear[0, 1] = False
    row = A.matched((x, clear), (y, np.ones_like(clear)), r, l)
    assert row == dict(total=64, right=32, left=32, both=16, both_clear=15, right_only=16,
                       left_only=16, neither=16, common_right=16, common_left=16, frame_total=4,
                       both_frames=1, both_clear_frames=0)


def test_thresholds_use_last_two_and_break_ties_in_order():
    passed = dict(right=True, left=True)

    def point(right, left, both, tests=passed):
        row = dict(total=100, right=right, left=left, both=both)
        return dict(**row, **A.thresholds(row, tests))

    assert point(70, 70, 60)["strong"]
    assert not point(70, 70, 59)["strong"]
    assert not point(69, 70, 60)["strong"]
    assert point(50, 50, 25)["reliable"]
    assert not point(50, 50, 24)["reliable"]
    assert not point(50, 50, 25, dict(right=True, left=False))["reliable"]
    rows = {"0": point(0, 0, 0), "500": point(70, 70, 59), "1000": point(80, 70, 60)}
    assert A.decision(rows, [0, 500, 1000]) == dict(
        last=[500, 1000], reliable=True, strong=False, worst_pct=70., worst_tick=500,
        worst_direction="right", worst_joint_pct=59.)
    rows["1000"] = point(50, 49, 24)
    result = A.decision(rows, [0, 500, 1000])
    assert not result["reliable"] and result["worst_direction"] == "left"
    assert result["worst_tick"] == 1000 and result["worst_joint_pct"] == 24.


def test_pairs_recount_ages_and_each_fresh_baseline():
    def score(correct):
        return dict(plus7=dict(external=dict(total=14336, correct=correct, clear_correct=correct)))

    scores, outputs = {}, {}
    for d in A.TESTS:
        truth = C.IDS[C.exam(d)[1][:, :, 6]]
        mask = np.ones_like(truth, bool)
        initial = np.where(mask if d == "left" else ~mask, truth, C.F.BLANK)
        outputs[d] = {0: (initial, mask), 500: (truth, mask), 1000: (truth, mask)}
        scores[d] = dict(copy=score(0), forecast_0=score(int((initial == truth).sum())),
                         forecast_500=score(truth.size), forecast_1000=score(truth.size))
    report = A.pairs(outputs, scores, [0, 500, 1000])
    row = report["results"]["1000"]
    assert row["ages"]["6"]["both_frames"] == 128
    assert row["both"] == 14336 and row["both_clear_frames"] == 896
    assert row["acquired"] == dict(right=True, left=False)
    assert not report["decision"]["reliable"]
