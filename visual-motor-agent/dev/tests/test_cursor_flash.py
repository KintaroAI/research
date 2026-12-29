"""Synthetic checks only. No maze layouts, archived probes or checkpoints."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import cursor_flash as study
import cursor_flash_verify as check
import cursor_memory as prior
import cursor_patches as patch


def frames(n=3):
    rng = np.random.default_rng(93)
    x = np.tile(rng.integers(256, size=(n, 2, 1, 64, 64), dtype=np.uint8), (1, 1, 68, 1, 1))
    x[..., :4, 8:56] = 18
    x[..., 6:14, 30:38] = rng.integers(256, size=(n, 2, 34, 8, 8), dtype=np.uint8).repeat(2, axis=2)
    return x


@pytest.mark.parametrize("label,width", study.WIDTH.items())
def test_overlay_and_clock(label, width):
    x = frames(9)
    clean = patch.windows(x).reshape(-1, 16, 4, 64, 64)
    lit = study.illuminate(x, width)
    active = check.schedule(9, label)
    np.testing.assert_array_equal(active, study.lights(9, width))
    np.testing.assert_array_equal(patch.windows(lit).reshape(clean.shape), check.overlay(clean, active))
    assert (lit != x).sum() == (0 if not width else 9*2*8*4*48)
    np.testing.assert_array_equal(prior.read_frames(lit), prior.read_frames(x))
    np.testing.assert_array_equal(active.sum(1), 0 if not width else 8)


def test_median_and_shift():
    # The two-frame primitive spans a packing boundary. The single spike at frame 9 disappears.
    movie = np.zeros((1, 2, 2, 64, 64, 64), np.uint8)
    movie[..., 9, 9, 9] = 200
    movie[..., 31:33, 25, 25] = 230
    movie[..., 0, 4, 4] = 7
    movie[..., 63, 4, 4] = 8
    original = movie.copy()
    denoised = study.median(movie.reshape(1, 2, 2, 16, 4, 64, 64)).reshape(movie.shape)
    expected = movie.copy()
    expected[..., 9, 9, 9] = 0
    np.testing.assert_array_equal(denoised, expected)
    np.testing.assert_array_equal(movie, original)


def test_balanced_influence_and_ties():
    x = np.zeros((1, 2, 2, 16, 4, 64, 64), np.uint8)
    assert not study.balanced(x).any()
    for arm in check.POLICIES[:-1]:
        np.testing.assert_array_equal(np.flatnonzero(study.addresses(x, arm)[0, 0, 0] >= 2), [0, 1, 2, 3])
    x[..., 14, :, :4, :4] = 255
    x[..., 5, :, 4:8, 4:8] = 1
    scores = study.balanced(x)
    np.testing.assert_array_equal(scores[:, 14], scores[:, 5])
    assert np.all((scores.sum(-1) <= 2**31) & (scores.sum(-1) > 2**31-32))
    x[..., 14, :, :, :] = 255
    scores = study.balanced(x)
    assert (scores[:, 14] > 2**37).all()


def test_no_privileged_pixels_in_raw_or_median():
    x = patch.windows(frames(4))
    for width in (1, 2):
        lit = patch.windows(study.illuminate(frames(4), width))
        for arm in ("Raw", "Median", "Balanced"):
            np.testing.assert_array_equal(study.addresses(lit, arm), study.addresses(np.flip(lit, axis=-2), arm))
        np.testing.assert_array_equal(study.addresses(lit, "Mask"), study.addresses(x, "Raw"))
        np.testing.assert_array_equal(study.addresses(lit, "Random"), study.addresses(x, "Random"))
        expected = x if width == 1 else lit
        np.testing.assert_array_equal(study.addresses(lit, "Median"), study.addresses(expected, "Raw"))


def test_independent_ranking_irregular_pixels():
    x = np.random.default_rng(13).integers(256, size=(5, 2, 2, 16, 4, 64, 64), dtype=np.uint8)
    copy = x.copy()
    for arm in check.POLICIES[:-1]:
        ranks = study.addresses(x, arm).reshape(-1, 16)
        for history, route in zip(x.reshape(-1, 16, 4, 64, 64), ranks, strict=True):
            assert sorted(check.ranking(history, arm)) == list(np.flatnonzero(route > 1))
    np.testing.assert_array_equal(copy, x)
    with pytest.raises(ValueError):
        study.addresses(x, "Unknown")


def test_bank_and_independent_recount(monkeypatch, tmp_path):
    n = 24
    monkeypatch.setattr(check.audit, "COUNT", n)
    monkeypatch.setattr(check.audit, "RECORDS", 4*n)
    monkeypatch.setattr(prior, "EXAMPLES", tuple(range(6)))
    monkeypatch.setattr(check.packets, "EXAMPLES", tuple(range(6)))
    target = np.zeros((n, 2, 56, 4), int)
    target[..., 3] = 4
    target[:, :, 12:16, 3] = 2
    target[:, :, 36:40, 3] = 3
    active = study.lights(n, 1)
    x = patch.windows(study.illuminate(frames(n), 1))
    for name in study.ARMS:
        actual = study.materialize(tmp_path, x, name)
        verified = check.verify_arm(tmp_path, x.reshape(4*n, 16, 4, 64, 64), name)
        for a, b in zip(actual, verified, strict=True):
            np.testing.assert_array_equal(a, b)
        _, ix, white = actual
        counts = study.allocation(target, ix, white, active)
        assert counts == check.selection(target, ix, white, active)
        for row in counts.values():
            assert sum(row[k] for k in ("event_only", "flash_only", "both", "neither")) == n*8
            assert row["flash_restored"][1] == n*16
        assert (tmp_path / (name+".bin")).stat().st_size == 24592*4*n
    file = tmp_path / "Mask.bin"
    file.write_bytes(file.read_bytes()[:-1])
    with pytest.raises(ValueError, match="budget"):
        check.verify_arm(tmp_path, x.reshape(4*n, 16, 4, 64, 64), "Mask")


@pytest.mark.parametrize("clean,raw,random,candidate,answer", [
    (137, 108, 108, 137, "success"), (136, 108, 108, 144, "negative"),
    (144, 116, 5, 144, "inconclusive"), (144, 115, 1, 144, "success"),
    (144, 115, 120, 120, "negative"), (144, 3, 5, 71, "negative"),
    (137, 100, 108, 136, "inconclusive"),
])
def test_decision_boundaries(clean, raw, random, candidate, answer):
    results = {c: {name: {key: {"complete": [144, 144]} for key in prior.LAYOUTS} for name in study.ARMS}
               for c in study.WIDTH}
    results["Clean"]["Median"]["crowded"]["complete"][0] = clean
    for name, val in (("Raw", raw), ("Random", random), ("Median", candidate)):
        for g in prior.LAYOUTS:
            results["Single"][name][g]["complete"][0] = val
    assert study.decision(results, "Single", "Median") == check.decision(results, "Single", "Median") == answer


def test_protocol_requirements():
    spec = Path(__file__).resolve().parents[1] / study.SPEC.name
    if not spec.is_file():
        spec = study.SPEC
    protocol = json.loads(spec.read_text())
    assert hashlib.sha256(spec.with_suffix(".md").read_bytes()).hexdigest() == protocol["plan_sha256"]
    checks, _ = prior.lab()
    gates = [checks.Requirement(**r) for part in ("input", "control", "measurement") for r in protocol[part]]
    perfect = {(r.metric, r.group): (1 if r.op in (">=", ">") else r.limit, r.min_count) for r in gates}
    assert len(perfect) == len(gates) == 157
    assert checks.assess(protocol["claim"], gates, perfect)["passed"]
    perfect.pop(("exact pair", "Paired/shifted/overlap"))
    assert not checks.assess(protocol["claim"], gates, perfect)["passed"]


def test_media():
    import cursor_flash_media as pages
    samples = np.zeros((6, 2, 2, 56, 64, 64), "u1")
    labels = np.zeros((6, 2, 2, 56, 4), int)
    labels[..., 3] = 4
    labels[:, :, :, 4:8, 3] = 1
    labels[:, :, :, 5:7, 0] = 6
    labels[:, :, :, 12:16, 3] = 3
    rows = dict(frame={k: samples for k in pages.NAMES}, trace={k: labels for k in pages.NAMES},
                maps={k: np.tile(np.arange(16) % 6, (6, 2, 2, 1)) for k in pages.NAMES[1:]},
                scores={k: dict(crowded=dict(complete=[2, 144]), spread=dict(complete=[3, 144]))
                        for k in pages.NAMES[1:]})
    groups = {label: rows for label in study.WIDTH}
    assert pages.chart(groups).image.size == (960, 598)
    assert pages.scene(rows, "Single", 0, 0, 1, 5).image.size == (1280, 720)
    html = pages.dashboard(groups)
    assert "DATA_HERE" not in html and "24,592 bytes" in html and "Paired" in html and "00488" in html


def test_gate_groups_and_counts_on_mock_labels(monkeypatch):
    # Exercise the old physical-gate labels without any game runs, prior artifacts or regressions.
    from types import SimpleNamespace
    monkeypatch.setattr(check.audit, "COUNT", 2)
    regression = lambda _: [("V450", {"passed": False}), ("V451", {"passed": True})]
    monkeypatch.setattr(prior, "lab", lambda: (None, SimpleNamespace(regression=regression)))
    target = np.zeros((2, 2, 56, 4), int)
    target[..., 3] = 4
    for order in range(2):
        for command in range(4):
            t = 8 + 2*command + 12*order
            target[:, order, t:t+2, 3] = command
            target[:, order, t+1, 0] = int(command < 2)
    mock = np.repeat(target[:, :, None], 2, axis=2)
    rows = check.audit.prerequisites(target, mock)
    spec = Path(__file__).resolve().parents[1] / study.SPEC.name
    protocol = json.loads((spec if spec.is_file() else study.SPEC).read_text())
    gates = [r for kind in ("input", "control", "measurement") for r in protocol[kind]]
    for condition in check.CONDITIONS:
        keys = {(r["metric"], condition+"/"+r["group"]) for r in rows}
        keys.update(("errors", condition+"/"+group) for group in ("address and size", "direct pixels",
                    "corrupted records", "all physical labels", "overlay"))
        if condition != "Clean":
            keys.update(("flashed frames", condition+"/"+group) for group in ("event", "idle"))
        assert keys == {(r["metric"], r["group"]) for r in gates if r["group"].startswith(condition+"/")}
