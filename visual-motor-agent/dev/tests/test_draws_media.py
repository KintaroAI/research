"""Check the sample, sign of the comparison, and forecast before feedback."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

import draws_media as M


def test_paired_chart(tmp_path):
    rows = []
    for seed in range(1, 513):
        cost = seed % 4
        live = {a: dict(errors=706, false=0, wrong_frames=1816, delay=165.1) for a in M.POLICIES}
        live["Three"].update(errors=706-16*(4-4*cost), saved=4, recovery=4*cost, false=cost)
        rows.append(dict(seed=seed, live=live, bursts=live))
    saved, false = M.paired(rows)
    assert saved[:4].tolist() == [0, -64, -128, 64]
    assert false[:4].tolist() == [1, 2, 3, 0]
    path = tmp_path/"chart.png"
    M.accuracy(rows, saved, false, path)
    assert Image.open(path).width == 960 and path.stat().st_size < 200000
    with pytest.raises(ValueError, match="seed order"):
        M.paired(rows + [rows[0]])
    rows[0]["live"]["Three"]["errors"] += 1
    with pytest.raises(ValueError, match="cost"):
        M.paired(rows)


def test_outcome_hidden_until_reveal():
    page = np.full((2, 2, 64, 64), 81, np.uint8)
    state = np.zeros((2, 2), np.int8)
    d = SimpleNamespace(actual=[M.B.N]*2, index=np.arange(2), route=state, after=state, noise=[False]*2,
                        last=page, prediction=page+1, displayed=page+2, target=page+3, hits=state)
    live = SimpleNamespace(data=d, right=state, band=np.full((2, 2, 2, 64), 22, np.uint8))
    for reveal in (False, True):
        frame = M.event(live, d.index, 0, reveal).image
        for j, value in enumerate((81, 82, 82, 83, 84)):
            square = frame.crop((96+368*j, 350, 352+368*j, 606))
            assert bool((np.asarray(square) == value).all()) == (j < 3 or reveal)
