"""Synthetic CPU fixtures for the three-world training and activity audit."""
import hashlib
import json

import numpy as np
import pytest
import torch

from challenge_bank import Policy
import pages_audit as A


def test_independent_episode_order_and_offsets(monkeypatch, tmp_path):
    for seed in (1, 2):
        expected = (["court", "discs"] if seed == 1 else ["discs", "court"])
        blocks = (expected+["text"])*30 + expected*15 + ["text"]*3
        assert A.plan(seed) == np.repeat(blocks, 4).tolist()
        assert [A.plan(seed).count(d)*500 for d in A.WORLDS] == [90000, 90000, 66000]
    with pytest.raises(ValueError):
        A.plan(3)
    # Exercise both disjoint text offsets and continuation across a long absence.
    train = np.arange(270000) % 65
    monkeypatch.setattr(A, "characters", lambda split, path: train)
    monkeypatch.setattr(A, "render", lambda ids, cell: ids)
    raw = np.broadcast_to(np.zeros((), np.uint8), (90000, 64, 64))
    monkeypatch.setattr(A.np, "load", lambda *a, **k: raw)
    monkeypatch.setattr(A.hashlib, "sha256", lambda x: type("Hash", (), {"hexdigest": lambda self: "ok"})())
    monkeypatch.setattr(A, "HASHES", dict.fromkeys(A.HASHES, "ok"))
    for seed, offset in ((1, 0), (2, 200000)):
        episodes = A.episodes(tmp_path, seed, tmp_path, A.plan(seed))
        first = next(f for k, f in enumerate(episodes) if k == 8)
        np.testing.assert_array_equal(first, train[offset:offset+500])
        last = list(episodes)[-1]
        np.testing.assert_array_equal(last, train[offset+65500:offset+66000])


@pytest.mark.parametrize("size", [20, 4])
def test_calibration_prefix_and_saved_probe_scores(tmp_path, monkeypatch, size):
    monkeypatch.setattr(A, "SAVES", (0, 500, 1000))
    frames = np.broadcast_to((np.arange(1000) % 256).astype(np.uint8)[:, None, None], (1000, 64, 64)).copy()
    stream = [frames[:500], frames[500:]]
    for t in A.SAVES:
        (tmp_path / f"ready_{t}").write_text(hashlib.sha256(frames[:t or 32]).hexdigest())
    pixels = np.full((size, 8, 64, 64), .5, np.float32)
    errors = ((pixels - frames[24:32]/np.float32(255))**2).mean((1, 2, 3))
    np.savez(tmp_path / "calibration.npz", errors=errors, pixels=pixels, selected=np.array([0, 1, size-1]))
    origins = np.arange(501)
    origins[[0, 500]] = [39, 523]
    archived = np.zeros((2, 4, 8, 64, 64), np.float32)
    error = np.zeros((501, 4), np.float32)
    for i, pos in enumerate((0, 500)):
        t = origins[pos]
        error[pos] = ((archived[i]-frames[t+1:t+9]/np.float32(255))**2).mean((1, 2, 3))
    samples = dict(indices=np.array([0, 500]), pixels=archived)
    args = (tmp_path, stream, dict(origin=origins, errors=error), samples, 1000, size)
    selected, prefixes = A.inputs(*args)
    assert selected.tolist() == [0, 1, size-1] and len(prefixes) == 3
    archived[1, 3] = 1.
    with pytest.raises(AssertionError):
        A.inputs(*args)
    archived[1, 3] = 0.
    (tmp_path / "ready_0").write_text(prefixes["500"])
    with pytest.raises(ValueError, match="Input changed at 0"):
        A.inputs(*args)


def traces(seed, size=20):
    """Create all three stages using the production policy, with a tie, two swaps and a quiet period."""
    order = A.plan(seed)
    starts = np.flatnonzero(np.arange(len(order)*500) % 500 < 469)
    origins = starts[starts % 500 % 16 == 0][1:]+23
    n = len(origins)
    selected = np.array([0, 1, size-1])
    policy = Policy(seed, size)
    team = selected.tolist()
    ids = np.empty((n, 4), np.uint8)
    after = np.empty((n, 3), np.uint8)
    swap = np.empty(n, np.int8)
    errors = np.tile(np.array([.2, .4, .6, .2], np.float32), (n, 1))
    errors[1, 3] = .1
    errors[2, 3] = .9
    for i in range(n):
        entrants = [*team, policy.outsider(team)]
        team, swap[i] = policy.verdict(entrants, errors[i])
        ids[i], after[i] = entrants, team
    contests = dict(origin=origins, ids=ids, errors=errors, swap=swap, after=after)
    # The verdict takes effect strictly after the last training frame of its window.
    index = np.searchsorted(origins+8, starts+31, side="left")
    active = np.vstack((selected.astype(np.uint8), after))[index]
    train = dict(starts=starts, ids=active, losses=np.zeros((len(starts), 3, 2), np.float32))
    return selected, train, contests


def test_all_contest_clocks_half_counts_and_activity(tmp_path):
    selected, train, contests = traces(2)
    names = A.plan(2)
    (tmp_path / "info.json").write_text(json.dumps(dict(episodes=names)))
    for data, key, per in ((train, "training", 469), (contests, "contests", 30)):
        for tick in A.TRACE:
            n = tick//500*per-int(key == "contests")
            np.savez(tmp_path / f"{key}_{tick}.npz", **{k: a[:n] for k, a in data.items()})
        A.trace(tmp_path, key, 246000)
    winners = A.decisions(2, selected, train, contests, 246000)
    assert len(winners) == 14759 and contests["swap"][:3].tolist() == [-1, 0, 2]
    assert winners[1] == 0 and winners[2] == contests["ids"][1, 3]
    result = A.behavior(tmp_path, names, train, contests, winners, 246000)
    assert all(x["same_team"] and x["same_leader"] for x in result["stability"].values())
    stages = result["stages"]
    assert [s["overall"]["contests"] for s in stages.values()] == [10799, 3600, 360]
    assert [s["overall"]["updates"] for s in stages.values()] == [168840, 56280, 5628]
    assert stages["joint"]["overall"]["swaps"] == 2
    assert set(stages["withheld"]["worlds"]) == {"court", "discs"}
    assert set(stages["return"]["worlds"]) == {"text"}
    assert result["late"]["overall"]["entry_comparisons"] == 14
    for d, row in result["late"]["worlds"].items():
        assert row["contests"] == 600 and row["updates"] == 9380
        assert row["within_comparisons"] == 595
        assert sum(row["win_share"]) == 1 and sum(row["active_fraction"]) == 3
        assert row["wins"] == result["activity"]["late"][d]["wins"]
        assert row["team"][0] == int(winners[-1])
    contests["swap"][1] = -1
    with pytest.raises(ValueError, match="displaced"):
        A.decisions(2, selected, train, contests, 246000)
    contests["swap"][1] = 0
    train["ids"][100] = 17
    with pytest.raises(AssertionError):
        A.decisions(2, selected, train, contests, 246000)
    np.savez(tmp_path / "training_180000.npz", starts=train["starts"][:123],
             ids=train["ids"][:123], losses=train["losses"][:123])
    with pytest.raises(AssertionError):
        A.trace(tmp_path, "training", 246000)


def test_boundaries_separate_winner_changes_and_swaps():
    names = ["court", "court", "text"]
    t = np.array([23, 39, 523, 1023, 1039])
    train = dict(starts=t-23, ids=np.tile([2, 1, 0], (5, 1)))
    contests = dict(origin=t, swap=np.array([-1, -1, 2, -1, 0]))
    rows = A.interval(names, train, contests, np.array([1, 0, 0, 2, 2]), 0, 1500)
    court, text = rows["worlds"]["court"], rows["worlds"]["text"]
    assert court["within_changes"] == 1 and court["within_comparisons"] == 2
    assert text["entry_changes"] == text["entry_comparisons"] == 1
    assert text["within_changes"] == 0 and text["within_comparisons"] == 1
    assert court["worst_swaps"] == text["best_swaps"] == 1


def test_source_initial_draws_and_metric_log(tmp_path, monkeypatch):
    class Tiny(torch.nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.eye = torch.nn.Linear(1, 1)
            self.predictor = torch.nn.Linear(2, 1)

    monkeypatch.setattr(A, "WIDTH", 3)
    monkeypatch.setattr(A.L, "Model", Tiny)
    cfg = dict(clip=4, block=8)
    codec = Tiny(cfg)
    del codec.predictor
    path = tmp_path / "vision_40000.pt"
    torch.save(dict(seed=1, tick=40000, cell=16, domains=A.WORLDS, model=cfg, state=codec.state_dict()), path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(accepted=True, tick=40000, cell=16, checkpoints={"40000": dict(codec=digest)})
    (tmp_path / "letters.json").write_text(json.dumps(report))
    assert A.source(tmp_path) == (digest, cfg, 2)
    assert A.initial(1, cfg) == A.initial(1, cfg) != A.initial(2, cfg)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="vision source"):
        A.source(tmp_path)

    ids = np.tile([0, 1, 19], (938, 1))
    train = dict(ids=ids, losses=np.ones((938, 3, 2), np.float32))
    counts = np.bincount(ids.ravel()).tolist()
    row = dict(tick=1000, updates=938, contests=59, domain="court", counts=counts, losses=[1., 1.])
    log = tmp_path / "metrics.jsonl"
    log.write_text(json.dumps(row)+"\n")
    A.metrics(tmp_path, train, A.plan(1), 1000)
    with pytest.raises(ValueError, match="world"):
        A.metrics(tmp_path, train, A.plan(2), 1000)
    row["losses"][0] = 2.
    log.write_text(json.dumps(row)+"\n")
    with pytest.raises(AssertionError):
        A.metrics(tmp_path, train, A.plan(1), 1000)


@pytest.mark.parametrize("size", [20, 4])
def test_private_steps_and_change_masks(tmp_path, monkeypatch, size):
    monkeypatch.setattr(A, "SAVES", (0, 500, 1000))
    monkeypatch.setattr(A, "TRACE", (500, 1000))
    monkeypatch.setattr(A, "WIDTH", 3)
    active = np.repeat([[0, 1, size-1], [0, 1, 2]], 469, axis=0).astype(np.uint8)
    meta = dict(arm="Pages", seed=1, base_sha256="sha")
    init = torch.arange(size*3, dtype=torch.float32).view(size, 3)
    hashes = [A.hash_row(row) for row in init]
    for t in A.SAVES:
        n = t//500*469
        steps = torch.from_numpy(np.bincount(active[:n].ravel(), minlength=size))
        record = dict(**meta, tick=t, updates=n, active=torch.tensor(active[max(n-1, 0)]).long(),
                      weights=init+steps[:, None], steps=steps)
        torch.save(record, tmp_path / f"{t}.pt")
        opt = dict(steps=steps, moments=steps[:, None, None].repeat(1, 2, 3).float())
        torch.save(opt, tmp_path / f"optimizers_{t}.pt")
    args = tmp_path, meta, hashes, active, 1000, size
    A.snapshots(*args)
    record["weights"][size-1, 1] += 1
    torch.save(record, tmp_path / "1000.pt")
    with pytest.raises(AssertionError):
        A.snapshots(*args)
    record["weights"][size-1, 1] -= 1
    torch.save(record, tmp_path / "1000.pt")
    opt["moments"][size-1, 0, 0] += 1
    torch.save(opt, tmp_path / "optimizers_1000.pt")
    with pytest.raises(AssertionError):
        A.snapshots(*args)
    opt["moments"][0, 1, 0] = -1
    torch.save(opt, tmp_path / "optimizers_1000.pt")
    with pytest.raises(ValueError, match="moments"):
        A.snapshots(*args)


def test_four_predictors_have_one_eligible_challenger(tmp_path):
    selected, train, contests = traces(1, 4)
    assert selected.tolist() == [0, 1, 3]
    assert np.all(np.sort(contests["ids"], axis=1) == np.arange(4))
    names = A.plan(1)
    (tmp_path / "info.json").write_text(json.dumps(dict(episodes=names, bank=4)))
    np.savez(tmp_path / "training_180000.npz", **{k: x[:168840] for k, x in train.items()})
    np.savez(tmp_path / "contests_180000.npz", **{k: x[:10799] for k, x in contests.items()})
    winners = A.decisions(1, selected, train, contests, 246000, size=4)
    result = A.behavior(tmp_path, names, train, contests, winners, 246000, size=4)
    for stage in result["stages"].values():
        for group in [stage["overall"], *stage["worlds"].values()]:
            assert len(group["active"]) == len(group["wins"]) == 4
            assert sum(group["active"]) == 3*group["updates"]
            assert sum(group["wins"]) == group["contests"]
    # The outsider is known without a random draw. Duplicate an incumbent instead.
    contests["ids"][0, 3] = contests["ids"][0, 0]
    with pytest.raises(ValueError, match="challenger"):
        A.decisions(1, selected, train, contests, 246000, size=4)


def test_four_predictors_require_the_pinned_80k_vision(tmp_path, monkeypatch):
    class Tiny(torch.nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.eye = torch.nn.Linear(1, 1)
            self.predictor = torch.nn.Linear(2, 1)

    monkeypatch.setattr(A, "WIDTH", 3)
    monkeypatch.setattr(A.L, "Model", Tiny)
    cfg = dict(clip=4, block=8)
    net = Tiny(cfg)
    del net.predictor
    path = tmp_path / "vision_80000.pt"
    torch.save(dict(seed=1, tick=80000, cell=16, domains=A.WORLDS, model=cfg, state=net.state_dict()), path)
    with pytest.raises(ValueError, match="vision source"):
        A.source(tmp_path, 4)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(A.shared_vision, "SHA256", digest)
    assert A.source(tmp_path, 4) == (digest, cfg, 2)
    for seed in (1, 2):
        assert A.initial(seed, cfg, size=4) == A.initial(seed, cfg)[:4]
