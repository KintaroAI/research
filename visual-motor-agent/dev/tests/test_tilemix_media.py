"""Check that the offline viewer uses reference forecasts for the two controls."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tilemix_media as media


@pytest.mark.parametrize("study", [397, 398])
def test_readout_paths_and_order(study, monkeypatch, tmp_path):
    out, prior = tmp_path/"out", tmp_path/"prior"
    arms, ticks = media.STUDIES[study], (0, 12000)
    assert arms[:2] == ("Uniform", "Local")
    worlds = {w: {a: {"checks": {str(t): {m: {"pct": [w, a, m, t]} for m in media.METHODS}
                                   for t in ticks}} for a in arms} for w in media.KINDS}
    monkeypatch.setattr(media, "chosen", lambda path: path)
    forecasts, scores = media.load_forecasts(out, prior, arms, ticks, worlds)
    for w in worlds:
        for t in ticks:
            for j, a in enumerate(arms):
                root = prior if j < 2 else out
                assert forecasts[w][t][a] == root/w/a/f"forecast_{t}.npz"
                for m in media.METHODS:
                    assert scores[w][t][j][m] == [w, a, m, t]
    assert media.contrasts(study)[0] == (("Local", "Shuffled") if study == 397 else ("Ratio90", "Local"))
