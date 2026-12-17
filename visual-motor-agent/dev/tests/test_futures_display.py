"""Candidate order, matched start and archive guards for the vm-00189 figure."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
import futures_display as D


def test_candidates_from_records_only(tmp_path, monkeypatch):
    e, s = np.array([0, 0]), np.array([200, 700])
    exam = SimpleNamespace(seed=3001, regular=lambda: (e, s),
                           frames=np.broadcast_to(np.uint8(35), (1, 709, 64, 64)))
    monkeypatch.setattr(D.E, "recording", lambda w, name: exam)
    for world, _ in D.WORLDS:
        for arm in D.E.ARMS:
            base = tmp_path / world / "futures/spare3001" / f"{arm}_s1_60000"
            images = np.zeros((2, 3, 64, 64), np.uint8)
            images[1] = np.array([50, 120, 80])[:, None, None]
            logits = np.log([[.7, .1, .2], [.2, .6, .3]]) + 900
            D.E.save(base, dict(e=e, s=s, images=images, logits=logits),
                     dict(life=arm+"_s1", step=60000, world=world, exam="spare3001",
                          frames=D.E.FRAMES[world]["spare3001"], seed=3001, starts=2, tick=8))
    tiles, p = D.read(tmp_path, "court", "Winner", exam)
    np.testing.assert_array_equal(tiles[:, 0, 0], [50, 120, 80])
    np.testing.assert_allclose(p, np.array([2, 6, 3])/11)
    path = D.render(tmp_path)
    assert path == tmp_path / "images/candidates.png"
    assert path.stat().st_size <= D.R.MAX_KB * 1024
    with Image.open(path) as image:
        assert image.width <= D.R.MAX_W
        grey = np.asarray(image.convert("L"))
        for y in (170, 340):
            np.testing.assert_allclose(grey[y, [76, 216, 348, 480, 620, 752, 884]],
                                       [35, 50, 120, 80, 50, 120, 80], atol=2)

    marker = base.with_suffix(".json")
    meta = json.loads(marker.read_text())
    for key, bad in (("tick", 16), ("life", "Average_s1"), ("sha256", "invalid")):
        marker.write_text(json.dumps(dict(meta, **{key: bad})))
        with pytest.raises(ValueError, match="candidate record"):
            D.read(tmp_path, "court", "Winner", exam)
