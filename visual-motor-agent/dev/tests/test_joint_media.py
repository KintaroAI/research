"""Check time alignment, paired outcomes and displayed pixels without a live run."""
import numpy as np
from PIL import Image
import pytest

import cross_data
import joint_media as M


def trial(extended=False):
    times = [0, 500, 3000, 6000, 12000, 24000] + ([48000] if extended else [])
    info = dict(saves=times, stride=4, lr=0.0000075)
    rows = {str(t): dict(pct=dict(A=90, D=81, joint=j*11, Discs=55)) for j, t in enumerate(times)}
    baseline = {k: dict(v["pct"], joint=1) for k, v in rows.items() if k != "6000"}
    return M.series(info, dict(rows=rows, baseline=baseline))


@pytest.mark.parametrize("extended", [False, True])
def test_plot_missing_comparison(extended, tmp_path):
    run = trial(extended)
    assert np.isnan(run.gentle[3]).all()
    assert run.gentle[4, 0] == 1 and run.scores[4, 0] == 44
    assert "per 4 D updates" in M.schedule(run)
    assert M.schedule(run._replace(stride=1, lr=1.875e-6)) == "One A update per D update    /    Learning rate 0.000001875"
    assert [j for j, h, _ in M.sequence(len(run.times)) if h is None] == list(range(len(run.times)))
    path = tmp_path/"accuracy.png"
    M.accuracy(run, path)
    assert path.stat().st_size < 200000
    assert Image.open(path).width == 960


def test_scoring_frames_match_archive(tmp_path):
    frames = {}
    for i, k in enumerate(("A", "D", "Discs")):
        shape = (7, 128) if i < 2 else (1024,)
        frames[k] = np.full((*shape, 64, 64), i, np.uint8)
        frames[k+"_video"] = np.full((*shape[:-1], 8, 64, 64), i, np.uint8)
    path = tmp_path/"test.npz"
    np.savez(path, **frames)
    assert M.read(path)[:, 0, 0, 0].tolist() == [0, 1, 2]
    frames["D_video"][3, 6, 0, 0] = 5
    np.savez(path, **frames)
    with pytest.raises(ValueError, match="Unmatched D"):
        M.read(path)


def test_fixed_pair_and_video_layout():
    run = trial()
    exams = [cross_data.exam(k) for k in ("A", "D")]

    def panels(key, n):
        letters = [cross_data.render(e[key][3, 0]) for e in exams]
        return np.stack(letters + [np.full((n, 64, 64), 37, np.uint8)])

    history, future = panels("history", 24), panels("future", 8)
    clips = np.stack([future]*len(run.times))
    clips[0, 1] = future[0]
    case = M.local(history, future, clips, 1)
    assert (case.joint[:, :3] == -1).all()
    assert (case.joint[0, 6] == 0).any() and (case.joint[1, 6] == 1).any()
    assert (case.joint[0, 6] != 1).all() and (case.joint[1, 6] != 0).all()
    assert case.hits[1, 2, 6:].tolist() == [-1, 1]
    for h in (-23, 4, None):
        image = np.asarray(M.frame(run, case, 1, h))
        for i in range(3):
            p = (7 if i == 2 else 6) if h is None else h-1
            expected = ((history[i, h+23],) if h and h <= 0 else
                        (history[i, -1], future[i, p], clips[0, i, p], clips[1, i, p]))
            for k, target in enumerate(expected):
                x, y = 142+207*k, 198+246*i
                np.testing.assert_array_equal(image[y:y+192:3, x:x+192:3, 1], target)
