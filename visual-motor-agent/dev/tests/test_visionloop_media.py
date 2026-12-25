"""The gallery follows real tile errors and keeps clip and crop coordinates aligned."""
import numpy as np
import pytest

from visionloop_media import dashboard, failure, mismatch


def test_failure_prefers_new_error_at_last_pass():
    exact = np.ones((5, 3), dtype=bool)
    saved = (1, 2, 4, 5)
    assert failure(exact, saved) is None
    exact[0, 0] = False
    assert failure(exact, saved) == (0, 1)
    exact[1:4, 1] = False
    assert failure(exact, saved) == (1, 2)
    exact[4, 2] = False
    assert failure(exact, saved) == (2, 5)


def test_zoom_finds_the_wrong_frame_and_tile():
    target = np.full((4, 64, 64), 37, np.uint8)
    target[:, 41:48, 17:24] = 122
    output = target.copy()
    with pytest.raises(ValueError, match="No wrong tile"):
        mismatch(target, output)
    output[2, 41:48, 17:24] = 37
    assert mismatch(target, output) == (2, (12, 36))


def test_standalone_template(tmp_path):
    dashboard(tmp_path, [], {"target": np.zeros((2, 4, 64, 64), np.uint8)}, {}, [])
    html = (tmp_path/"comparison.html").read_text()
    for tag in ("STYLE", "CONTROLS", "READER", "CROP", "PAYLOAD"):
        assert "__"+tag+"__" not in html
    assert "function region(" in html and 'id="frame"' in html
    assert 'id="passes"' in html and '"target":"iVBOR' in html
