"""Check map orientation, model IDs and the selected +8 forecast."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import patchlearn_media as media


def test_map_and_whole_use_independent_model_choices(tmp_path):
    path = tmp_path/"forecast.npz"
    t8 = np.full((1024, 64, 64), 8, np.uint8)
    t10 = np.full_like(t8, 10)
    hard = np.zeros((1024, 8, 8), bool)
    hard[0, 3, 5] = True
    patched = t8.copy()
    patched[0, 24:32, 40:48] = 10
    data = dict(T8=t8, T10=t10, Hard=patched, Whole=t10, hard=hard, whole=np.ones(1024, bool))
    np.savez(path, **data)
    first, *_, last = media.chosen(path)
    assert first["hard"][3, 5] and first["whole"] == 1
    assert first["images"][:, 24, 40].tolist() == [8, 10, 10, 10]
    assert last["images"][:, 24, 40].tolist() == [8, 10, 10, 8]
    data["hard"] = hard.transpose(0, 2, 1)
    np.savez(path, **data)
    with pytest.raises(ValueError, match="disagree"):
        media.chosen(path)
