"""Synthetic checks for the five-way cursor comparison."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import growthrate_media as media


def test_archived_and_new_sources():
    roots = Path("new"), Path("parent"), Path("growth")
    assert media.source(*roots, "Base", 32) == roots[1]/"Ordinary/forecasts/100032.npz"
    assert media.source(*roots, "Base", 28) == roots[2]/"Base/forecasts/28.npz"
    assert media.source(*roots, "Grown", 32) == roots[2]/"Grown/forecasts/32.npz"
    for arm in media.NEW:
        assert media.source(*roots, arm, 32) == roots[0]/arm/"forecasts/32.npz"


def test_video_uses_first_start_then_first_differing_rate():
    miss, one, both = (dict(hit=v) for v in ([0, 0], [7, 0], [7, 10]))
    runs = {a: {16: [one, miss, one], 500: [both, one, miss]} for a in media.ARMS}
    runs["Base"][16] = [miss, one, one]
    runs["Frozen"][16] = [both, miss, miss]
    runs["Tenth"][16] = [one, one, one]
    runs["Hundredth"][16] = [one, both, miss]
    assert media.disagreement(runs, 16) == (1, "Tenth")
    assert media.disagreement(runs, 500) == (0, None)
    record = dict(arms=dict(Grown=dict(below80=[12, 16])))
    assert media.shots(record, runs) == [(0, 0, None), (16, 1, "Tenth"), (32, 0, None),
                                         (500, 0, None), (200000, 0, None)]


def test_comparison_with_grown_cannot_reverse_paired_labels(tmp_path, monkeypatch):
    hits = {a: [dict(hit=[5, 0])] for a in media.ARMS}
    hits["Frozen"] = [dict(hit=[0, 0])]
    ref = dict(both=1, lost=0, gained=0, neither=0)
    pairs = {a: {"0": ref} for a in media.ARMS}
    pairs["Frozen"] = {"0": dict(both=0, lost=1, gained=0, neither=0)}
    arms = {a: dict(scores={"0": a}) for a in media.ARMS}
    summary = dict(number=415, ticks=[0], paired=pairs, arms=arms)
    file = tmp_path/"summary.json"
    file.write_text(json.dumps(summary))
    monkeypatch.setattr(media, "TICKS", (0,))
    monkeypatch.setattr(media.depth, "records", lambda f, a, layouts: (None, hits[a]))
    data, runs = media.collect(tmp_path, tmp_path, tmp_path)
    assert data == summary
    assert runs["Frozen"][0][0]["hit"][0] == 0
    pairs["Frozen"]["0"].update(lost=0, gained=1)
    file.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="Wrong paired outcomes"):
        media.collect(tmp_path, tmp_path, tmp_path)


def test_verdict_excludes_reference_methods():
    d = {"delay": {a: a in ("Base", "Grown", "Hundredth") for a in media.ARMS}}
    assert media.verdict(d, "delay") == "Hundredth"
    d["delay"]["Hundredth"] = False
    assert media.verdict(d, "delay") == "None"


def test_plot_headings_fit_latest_possible_drop(monkeypatch):
    labels = []

    def capture(self, x, y, text, size, color, bold, anchor="lm"):
        if y == 176:
            width = media.cm.font(size, bold).getlength(text)
            labels.append((x, x+width) if anchor == "lm" else (x-width, x))

    monkeypatch.setattr(media.cm.Page, "text", capture)
    rows = {str(t): dict(held=dict(hit=180)) for t in media.TICKS}
    d = dict(arms={a: dict(below80=[100000, 200000], scores=rows) for a in media.ARMS})
    for a in (*media.NEW, "Base"):
        labels.clear()
        media.facet(media.cm.Page(), d, a, 0, 0)
        assert labels[0][1]+10 <= labels[1][0]
