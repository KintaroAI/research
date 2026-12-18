"""Synthetic pilot trajectories, switch controls, paired endpoint movies and image limits."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
import consolidation_media as M


def scores(first):
    data = dict(ticks=[8, 16, 32, 64, 100], steps=[2000, 5000, 10000, 15000, 20000], switch=120000)
    exam, seed, step, tick = np.indices((4, 2, 5, 5))
    for d, target in (("court", "ball"), ("discs", "food")):
        key = f"{first}_{d}_"
        values = (exam + 4*seed + 2*step + 3*tick) / 100
        before = .72 if d == first.lower() else .01
        data[key + "Before_" + target] = np.full((4, 2, 1, 5), before)
        for i, arm in enumerate(("Ordinary", "Decay", "Constant", "Slow")):
            data[key + arm + "_" + target] = values + .04*i
    return data


@pytest.mark.parametrize("first", ["Court", "Discs"])
def test_chart_keeps_seeds_switch_means_and_endpoint_separate(first, tmp_path):
    data = scores(first)
    d = first.lower()
    assert M.domains(first)[0] == d
    measured = M.series(data, first)
    mean, final, later = M.readings(measured[d, "Constant"])
    np.testing.assert_allclose(mean, [.165, .205])
    np.testing.assert_allclose(final, [.205, .245])
    np.testing.assert_allclose(later, [.235, .275])
    fig, ax = M.R.plt.subplots()
    try:
        M.trajectory(ax, measured, d, 2, 1.)
        switch, ordinary, decay, constant, slow = ax.lines
        np.testing.assert_allclose(switch.get_ydata(), [.72, .72])
        np.testing.assert_equal(constant.get_xdata(), [0, 2, 5, 10, 15, 20])
        np.testing.assert_allclose(constant.get_ydata(), [.72, .165, .185, .205, .225, .245])
        np.testing.assert_allclose([line.get_ydata()[-1] for line in (ordinary, decay, slow)], [.165, .205, .285])
    finally:
        M.R.plt.close(fig)
    path = tmp_path / "pilot.png"
    M.chart(data, first, path)
    with Image.open(path) as image:
        assert image.width == 960 and path.stat().st_size < 200000
    with pytest.raises(AssertionError):
        M.series(dict(data, steps=[1000, 5000, 10000, 15000, 20000]), first)
    data[f"{first}_court_Before_ball"] = data[f"{first}_court_Ordinary_ball"]
    with pytest.raises(ValueError, match="Before"):
        M.series(data, first)


@pytest.mark.parametrize("first", ["Court", "Discs"])
@pytest.mark.parametrize("domain", ["court", "discs"])
def test_paired_movie_sources_and_score_guards(first, domain, tmp_path, monkeypatch):
    markers = {domain: {name: name for name in M.E.EXAMS}}
    copies, starts = np.array([0, 1, 2, 3]), np.array([200, 325, 700, 450])
    closed = []

    def adapter(out, order, arm, seed, step):
        folder = M.A.source(out, order, arm, seed)
        return SimpleNamespace(key=[folder, step], close=lambda: closed.append(folder))

    def dreams(model, exam, e, s, horizon):
        assert horizon == 100
        return np.array([model.key + [c, t] for c, t in zip(e, s)], dtype=object), None

    def frames(exam, e, s, columns, real, scale, title, hold):
        assert real == 24 and scale == 4 and hold == 10
        assert "Exam 3001" in title and ("Retention" in title) == (domain == first.lower())
        assert all(M.V.font(12).getlength(label + " (watching)") < 64*scale for label, _ in columns)
        yield columns

    monkeypatch.setattr(M, "scenes", lambda exam: (copies, starts, ["example"]*4))
    monkeypatch.setattr(M.E, "fingerprint", lambda exam: exam)
    monkeypatch.setattr(M.E, "complete", lambda path, meta: meta["exam"] == "spare3001" and
                        path.parent == tmp_path / "exams" / domain / "spare3001")
    monkeypatch.setattr(M.A, "adapter", adapter)
    monkeypatch.setattr(M.W, "dreams", dreams)
    monkeypatch.setattr(M.V, "frames", frames)
    batch = M.predictions(tmp_path, first, domain, "spare3001", markers)
    assert len(closed) == 10
    clips = list(M.movie(None, first, domain, *batch))
    expected = [("Ordinary", 0), ("Ordinary", 20000), ("Decay", 20000),
                ("Constant", 20000), ("Constant", 20000)]
    for cols, copy, start in zip(clips, copies, starts, strict=True):
        assert [label for label, _ in cols] == ["At switch", "Ordinary · 20k", "Decay · 20k",
                                               "Constant · 20k", "Constant · slow only · 20k"]
        for i, ((_, rows), (arm, step)) in enumerate(zip(cols, expected, strict=True)):
            for j, seed in enumerate((1, 2)):
                path = tmp_path / f"{first}_{arm}_s{seed}"
                assert rows[j].tolist() == [path / "slow" if i == 4 else path, step, copy, start]
    with pytest.raises(ValueError, match="recording"):
        M.predictions(tmp_path, first, domain, "work", markers)
    monkeypatch.setattr(M.E, "complete", lambda *args: False)
    with pytest.raises(ValueError, match="damaged"):
        M.predictions(tmp_path, first, domain, "spare3001", markers)
