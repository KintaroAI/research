"""Cursor media alignment, trial selection and lossless command pixels."""
import base64
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import command_media as m


def test_switch_matches_updates_and_also_offers_a_frame_matched_pair():
    points = m.stages(408)
    assert all(c["ticks"]["Mixed"] == c["ticks"]["Fresh"] for c in points[:-1])
    assert points[-1]["ticks"] == {"Mixed": 100032, "Fresh": 100001}
    assert not points[-1]["aligned"]
    for a, t in points[-1]["ticks"].items():
        assert "32 Discs frames" in m.note(408, a, t)
    assert "0 Discs frames" in m.note(408, "Fresh", 100000)


def test_time_alignment_and_phase_boundaries():
    points = m.stages(409)
    assert len(points) == 7
    assert all(p["ticks"]["Return"]-p["ticks"]["Initial"] == 300000 for p in points)
    assert points[-1]["x"] == "12k"
    long = {p["origin"]: p for p in m.stages(410)}
    assert len(long) == 27
    assert [long[t]["phase"] for t in (100000, 100001, 300000, 300032)] == [
        "Cursor", "Away", "Away", "Return"]
    assert long[300000]["x"] == "200k" and long[300032]["x"] == "32"


def test_first_decision_and_first_tile_use_different_denominators():
    d = {"data": {"Mixed": {100000: {"held": {"hit": 144}, "clear": 540, "blank": 72}}}}
    assert [m.pct(d, m.stages(408)[0], "Mixed", key) for key in ("hit", "clear", "blank")] == [80, 75, 10]


def test_same_subset_different_pixel_predictions(tmp_path):
    p = tmp_path/"switch.npz"
    starts = np.array([[0, 1, 2]]*360+[[i, i, -1] for i in range(36)], dtype=np.int16)
    actions = np.zeros((396, 24), dtype="S1")
    actions[:360, :12] = b"?"
    actions[360:, 0] = b"C"
    boards = np.repeat(starts[:, None, :2], 25, axis=1)
    hits = np.zeros((396, 2), dtype=int)
    hits[360:, 0] = 1
    tiles = np.zeros((396, 24, 4, 16, 16), dtype=np.uint8)
    tiles[360:, 0] = m.draw(0, 0, "C")[:16, :16]
    tiles[0, :12, :, 0, 0] = np.arange(48).reshape(12, 4)
    np.savez_compressed(p, starts=starts, actions=actions, boards=boards, hit=hits, glyphs=tiles)
    score = dict(n=180, hit=0, second=0, readable=0)
    raw = dict(held=score, seen=score, click=dict(n=36, hit=36))
    _, rows = m.load_checkpoint(p, raw, dict(clear_tiles=0), starts)
    assert list(rows) == [*range(12), *range(180, 192), *range(360, 396)]
    assert rows[395]["hit"] == [1, 0] and rows[395]["a"] == "C"
    packed = m.cm.packed(rows[0])
    strip = np.asarray(Image.open(BytesIO(base64.b64decode(packed["pixels"]))))
    assert np.array_equal(strip.reshape(12, 16, 4, 16).transpose(0, 2, 1, 3), tiles[0, :12])
    with pytest.raises(ValueError, match="readable tile count"):
        m.load_checkpoint(p, raw, dict(clear_tiles=1), starts)
    with pytest.raises(ValueError, match="layouts"):
        m.load_checkpoint(p, raw, dict(clear_tiles=0), starts[::-1])


def test_thresholds_do_not_treat_zero_as_unavailable():
    d = dict(number=410, decision={"Slow": dict(acquired=True, retained=True, within_five_at=0)})
    assert "at 0" in m.threshold(d, "Slow")[1]
    d["decision"]["Slow"]["acquired"] = False
    assert m.threshold(d, "Slow") == ["Acquisition", "missed"]
