"""Synthetic two-world figures and the exact sources for the endpoint movies."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
import rehearsal_media as M


@pytest.mark.parametrize("first", [None, "Court", "Discs"])
def test_chart_columns_and_real_training_exposures(first, monkeypatch, tmp_path):
    data = dict(steps=M.E.STEPS, ticks=M.E.TICKS)
    study = "shared" if not first else "rehearsal"
    args = M.A.parser("").parse_args([study, "--out", str(tmp_path)])
    scene = SimpleNamespace()
    e, s = np.array([0]), np.array([200])
    markers = {d: {k: "example" for k in M.E.EXAMS} for d in M.E.DOMAINS}
    monkeypatch.setattr(M, "scenes", lambda _: (e, s, ["Sample"]))
    monkeypatch.setattr(M.E, "fingerprint", lambda _: "example")
    monkeypatch.setattr(M.E, "complete", lambda p, m: m["exam"] == "spare3001")
    monkeypatch.setattr(M.A, "adapter", lambda run, arm, seed, step, d:
                        SimpleNamespace(key=[step, seed], close=lambda: None))
    monkeypatch.setattr(M.W, "dreams", lambda a, *rest: (np.array([a.key]), None))
    monkeypatch.setattr(M.V, "frames", lambda ex, e, s, cols, **kw: [cols])
    for d, field in (("court", "ball"), ("discs", "food")):
        labels = M.series(first, d)
        expected = ["Mixed", "Shared", "Mask"] if not first else (
            ([first] if first.lower() == d else []) + [first + str(r) for r in (0, 1, 5, 10)])
        assert list(labels) == expected
        for arm in labels:
            data[f"{d}_{arm}_{field}"] = np.full((4, 2, len(M.A.steps(arm)), 5), .42)
        batch = M.predictions(args, d, labels, scene, markers)
        columns, = M.movie(scene, labels, "test", *batch)
        assert len(columns) == len(labels)
        for arm, (_, pair) in zip(expected, columns, strict=True):
            tick = 120000 if arm in ("Mask", "Court", "Discs") else 240000
            np.testing.assert_array_equal(pair, [[tick, 1], [tick, 2]])
    target = tmp_path / "chart.png"
    M.chart(data, first, target)
    with Image.open(target) as im:
        assert im.width == 960 and target.stat().st_size < 200000
