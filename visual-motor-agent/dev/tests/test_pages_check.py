"""Synthetic CPU tests for the independent three-world forecast audit."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import pages_check as C
import pages_eval as E
import pages_tables as T
from printed_baselines import predictions
from printed_read import read
from world.printed_world import render


def test_recompute_winners_before_swaps_and_deployment(tmp_path):
    (tmp_path / "info.json").write_text(json.dumps(dict(arm="Pages", seed=2, steps=C.SAVES, base_sha256="vision")))
    np.savez(tmp_path / "calibration.npz", errors=np.ones(20), selected=[0, 1, 19])
    starts = np.arange(246000)
    starts = starts[starts % 500 <= 468]
    active = np.tile(np.uint8([0, 1, 19]), (len(starts), 1))
    active[starts > 180000] = [0, 19, 2]
    np.savez(tmp_path / "training_246000.npz", ids=active)
    t = starts[(starts % 500) % 16 == 0][1:]
    ids = np.column_stack((active[np.searchsorted(starts, t)], np.full(len(t), 4)))
    errors = np.ones_like(ids, dtype=np.float32)
    errors[:, 3] = 0.  # The challenger must not count as the incumbent winner.
    errors[(t//2000)%3 == 0, 2] = .5
    errors[(t//2000)%3 == 1, 1] = .5
    np.savez(tmp_path / "contests_246000.npz", origin=t+23, ids=ids, errors=errors,
             after=active[np.searchsorted(starts, t)+1])
    for tick in C.SAVES:
        n = tick//500*469
        steps = np.bincount(active[:n].ravel(), minlength=20)
        torch.save(dict(arm="Pages", seed=2, tick=tick, updates=n, base_sha256="vision",
                        active=torch.tensor(active[max(0, n-1)]), steps=torch.tensor(steps)), tmp_path / f"{tick}.pt")
    labels, _ = C.lineups(tmp_path, 2, 246000)
    assert labels[180000] == dict(selected=[0, 1, 19], court=[1, 0, 2], discs=[19, 0, 1], text=[0, 1, 2])
    assert labels[240000] == labels[246000] == dict(selected=[0, 19, 2], original=[0, 1, 19])


def test_templates_and_baselines_recount_pixels_and_reject_changed_ids(tmp_path):
    train = np.resize(np.arange(65, dtype=np.uint8), 700)
    val = np.resize(np.arange(65, dtype=np.uint8), 110000)
    freq, mode = C.transitions(train)
    table = predictions(train, np.arange(65)[:, None])
    np.testing.assert_array_equal(table["bigram"], mode)
    assert not (table["frequency"] != freq).any()
    refs = [C.text_reference(val, freq, mode, r) for r in range(4)]
    frames = refs[0][1]
    np.testing.assert_array_equal(frames[0], render(val[:56], 16))
    data = {k: np.stack([ref[0][k] for ref in refs]) for k in refs[0][0]}
    images = np.full((4, 128, 6, 64, 64), C.BACKGROUND, np.uint8)
    t = data["origins"][..., None]+C.TIMES["text"]
    for r, pos, j in np.ndindex(t.shape):
        y, x = divmod(t[r, pos, j] % 16, 4)
        images[r, pos, j, 16*y:16*y+16, 16*x:16*x+16] = C.LETTERS[data["truth"][r, pos, j]]
    # Exactly half the ink of a period, tied with blank paper.
    patch = C.LETTERS[C.ALPHABET.index(".")].copy()
    patch.ravel()[np.flatnonzero(patch.ravel() == C.INK)[::2]] = C.BACKGROUND
    images[0, 0, 0, 32:48, :16] = patch
    model, clear = read(images.reshape(-1, 64, 64), t.ravel(), 16)
    assert model[0] == C.BLANK
    movie = np.zeros((16, 32, 64, 64), np.uint8)
    movie[:, np.array(C.TIMES["text"])-1] = images[0, :16]
    data.update(model=model.reshape(t.shape).astype(np.uint8), clear=clear.reshape(t.shape), images=images,
                ids=[0, 4, 2], horizons=C.TIMES["text"], recordings=list(C.OPEN),
                observed=frames[:, :24], future=frames[:, 24:], movie=movie)
    path = tmp_path / "text.npz"
    np.savez_compressed(path, **data)
    scores, hits, _, _ = C.check_archive(path, 1, "text", data["ids"], refs)
    assert hits.sum() == 511
    for label in ("model", *C.BASELINES):
        assert C.text_table(scores, label) == T.text(data, label)
    data["bigram"][2, 10, 4] ^= 1
    np.savez_compressed(path, **data)
    with pytest.raises(AssertionError):
        C.check_archive(path, 1, "text", data["ids"], refs)


def test_read_things_recounts_visible_missed_and_ineligible():
    def things(e, t):
        obj = np.zeros((len(e), 64, 64), bool)
        obj[:, 12:14, 12:14] = True
        return [dict(kind="ball", shape=obj, paint=200., B=np.zeros_like(obj), paintable=True,
                     ok=t != 116, wrap=False, axis="xy")]

    scene = SimpleNamespace(things=things)
    e, s = np.zeros(2, int), np.array([50, 100])
    images = np.zeros((2, 3, 64, 64), np.uint8)
    images[:, 0, 12:14, 14:16] = 200
    images[:, 1, 12:14, 15:17] = 200
    fields, scores = C.motion_counts(scene, "court", images, dict(episodes=e, origins=s))
    expected, report = E.motion_scores(scene, e, s, images, "ball")
    C.compare(expected, fields, "Motion")
    assert scores == report
    assert scores["8"]["held"] == 1 and scores["16"]["n"] == 1 and scores["16"]["held"] == 0
    assert scores["16"]["lost"] == 0 and scores["32"]["lost"] == 1
    records = {str(r): scores for r in C.OPEN}
    assert C.motion_table(records) == T.motion({k: np.stack([v]*4) for k, v in fields.items()})


def test_recomputed_decisions_and_turnover():
    a, b = np.array([True, True, False, False]), np.array([True, False, True, False])
    counts = C.turnover(a, b, np.array([True, True, True, False]))
    assert counts == dict(n=3, initial=2, final=2, retained=1, gained=1, lost=1)
    runs = {}
    for seed in (1, 2):
        spec = {d: dict(gaps={o: .025 for o in C.DOMAINS if o != d}) for d in C.DOMAINS}
        text = dict(start=.25, selected=.1875, original=.25)
        runs[seed] = dict(acquisition=dict(gain=.025), specialization=spec, retention={"240000": {"text": text}})
    assert C.decisions(runs, 180000)["text_decline"] == dict(selected=None, original=None)
    assert C.decisions(runs, 246000)["text_decline"] == dict(selected=True, original=False)
    runs[2]["acquisition"]["gain"] = .019999
    runs[1]["specialization"]["text"]["gaps"]["court"] = 0.
    checks = C.decisions(runs, 246000)
    assert not checks["text_acquired"] and not checks["specialization"]["text"]
    assert checks["text_decline"] == dict(selected=None, original=None)


def test_four_predictor_lineups_validate_vision_and_only_outsider(tmp_path):
    info = dict(arm="Pages", seed=1, bank=4, steps=C.SAVES, base_sha256=C.shared_vision.SHA256)
    (tmp_path / "info.json").write_text(json.dumps(info))
    np.savez(tmp_path / "calibration.npz", errors=np.ones(4), selected=[0, 1, 3])
    starts = np.arange(246000)
    starts = starts[starts % 500 <= 468]
    active = np.tile(np.uint8([0, 1, 3]), (len(starts), 1))
    np.savez(tmp_path / "training_246000.npz", ids=active)
    origins = starts[(starts % 500) % 16 == 0][1:]+23
    entrants = np.tile(np.uint8([0, 1, 3, 2]), (len(origins), 1))
    errors = np.ones_like(entrants, dtype=np.float32)
    errors[np.arange(len(origins)), (origins//2000)%3] = .5
    errors[:, 3] = .75

    def save():
        np.savez(tmp_path / "contests_246000.npz", origin=origins, ids=entrants, errors=errors,
                 after=active[:len(origins)])

    save()
    for tick in C.SAVES:
        n = tick//500*469
        torch.save(dict(arm="Pages", seed=1, tick=tick, updates=n, base_sha256=info["base_sha256"],
                        active=torch.tensor([0, 1, 3]), steps=torch.tensor([n, n, 0, n])), tmp_path / f"{tick}.pt")
    with pytest.raises(ValueError, match="predictor count"):
        C.lineups(tmp_path, 1, 246000)
    teams, base = C.lineups(tmp_path, 1, 246000, size=4)
    assert base == C.shared_vision.SHA256
    assert teams[180000] == dict(selected=[0, 1, 3], court=[0, 1, 2], discs=[1, 0, 2], text=[3, 0, 1])
    assert teams[240000] == teams[246000] == dict(selected=[0, 1, 3], original=[0, 1, 3])
    entrants[2, 3] = 0
    save()
    with pytest.raises(ValueError, match="sole challenger"):
        C.lineups(tmp_path, 1, 246000, size=4)
    info["base_sha256"] = "different"
    (tmp_path / "info.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="vision source"):
        C.lineups(tmp_path, 1, 246000, size=4)
