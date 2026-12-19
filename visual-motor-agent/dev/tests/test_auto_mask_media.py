"""Task 00215. Response curves and first-switch examples use saved choices."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
import auto_mask_media as M


def trace():
    """Even copies enter Discs first. Set the first 3 or 15 choices wrong after each switch."""
    choices = np.full((16, 4000), -1, np.int8)
    for copy in range(16):
        for visit in range(1, 32):
            world = (copy+visit) % 2
            left = visit*125
            choices[copy, left:left+125] = world
            choices[copy, left:left+(3 if world else 15)] = 1-world
    return choices


def test_response_counts_both_orders_and_excludes_startup():
    choices = trace()
    for route, delay in [(0, 15), (1, 3)]:
        at, by, n = M.responses([choices]*4, route)
        assert n == 992
        np.testing.assert_equal(at, np.arange(125) >= delay)
        np.testing.assert_equal(by, np.arange(118) >= delay)
    # On copy 0 the first switch enters Discs. Never settle on this visit.
    choices[0, 125:250] = 0
    at, by, n = M.responses([choices], 1)
    assert n == 248 and at[-1] == by[-1] == 247/248
    choices[0, 125] = -1
    with pytest.raises(ValueError, match="Missing"):
        M.responses([choices], 1)


def test_run_start_requires_seven_more_correct_choices():
    choices = trace().reshape(16, 32, 125)
    choices[:, 1:, 22] = 1
    at, by, _ = M.responses([choices.reshape(16, 4000)], 0)
    assert at[15] == 1 and at[22] == 0
    assert by[15] == by[22] == 0 and by[23] == 1


def test_chart_only_reads_both_seeds_and_all_open_recordings(tmp_path, monkeypatch):
    reads = []
    choices = trace()

    def read(out, mixed, seed, name):
        reads.append((seed, name))
        return choices, None

    monkeypatch.setattr(M.A, "read", read)
    path = tmp_path / "images" / "automatic.png"
    M.render(tmp_path, None, None, path, chart_only=True)
    assert reads == [(seed, name) for seed in (1, 2) for name in ("work", "spare3001", "spare3002", "spare3003")]
    assert not (tmp_path / "videos").exists()
    with Image.open(path) as image:
        assert image.width == 960 and path.stat().st_size <= 200000


def test_movie_first_switches_use_saved_mask_and_exact_forecast_batch(tmp_path, monkeypatch):
    choice = trace()
    error = np.zeros((*choice.shape, 2), np.int64)
    for i in (0, 1):
        error[:, :, i] = choice != i
    frames = np.broadcast_to(np.uint8(0), (16, 4000, 64, 64))
    pair = {name: SimpleNamespace(frames=frames) for name in M.A.ROUTES}
    monkeypatch.setattr(M.A, "exams", lambda *args: pair)
    monkeypatch.setattr(M.A, "stream", lambda _: frames)
    monkeypatch.setattr(M.F, "inputs", lambda *args, **kwargs: (choice, dict(exam="work", training_seed=1)))
    closed = []

    def adapter(root, arm, seed, step, domain):
        assert (arm, seed, step) == ("Routed", 1, 240000)
        return SimpleNamespace(value=M.A.ROUTES.index(domain)+1, close=lambda: closed.append(domain))

    def predictions(model, stream, e, g):
        assert len(g) == len(e) == 64 and stream is frames
        return np.broadcast_to(np.uint8(model.value), (64, 32, 64, 64))

    def load(path, meta):
        e, s, g = M.F.starts(meta["domain"], meta["offset"])
        route = M.A.ROUTES.index(meta["domain"])
        values = choice[e, g] if meta["arm"] == "auto" else np.full(len(e), route)
        sq = np.repeat((values.astype(int)[:, None]+1)**2 * 4096, 3, axis=1)
        return dict(e=e, s=s, g=g, ticks=[8, 16, 32], sq=sq), None

    monkeypatch.setattr(M.A.F, "adapter", adapter)
    monkeypatch.setattr(M.F, "predictions", predictions)
    monkeypatch.setattr(M.F, "load", load)
    examples = list(M.examples(tmp_path, None, None, (choice, error)))
    assert closed == ["discs", "court"]
    assert [(a[1], a[3]) for a in examples] == [
        (copy, offset) for copy in (0, 1) for offset in (0, 3, 7, 15, 23, 31, 63)]
    for exam, copy, local, offset, selected, errors, history, truth, paths in examples:
        assert local == 137+offset
        assert selected == errors.argmin() == int(choice[copy, 125+offset])
        assert len(history) == 24 and len(truth) == 32
        assert paths[1-copy][0, 0, 0] == 2-copy and paths[selected][0, 0, 0] == 1+selected
    monkeypatch.setattr(M.F, "predictions", lambda *args: np.zeros((64, 32, 64, 64), np.uint8))
    with pytest.raises(AssertionError):
        next(M.examples(tmp_path, None, None, (choice, error)))


def test_movie_timing_truth_known_and_selected():
    exam = SimpleNamespace(kind="breakout", S=64, state={"live": np.zeros((2, 300), bool)})
    history = np.broadcast_to(np.uint8(99), (24, 64, 64))
    truth = np.broadcast_to(np.arange(1, 33, dtype=np.uint8)[:, None, None], (32, 64, 64))
    paths = {0: truth+40, 1: truth+80}
    film = M.scene(exam, 1, 137, 0, 1, np.array([32, 0]), history, truth, paths)
    ticks = [0]*6 + list(range(1, 17)) + [16]*6 + list(range(17, 33)) + [32]*4
    for frame, h in zip(film, ticks, strict=True):
        assert frame.shape == (720, 1280, 3)
        np.testing.assert_array_equal(frame[300, [50, 458, 866], 0], [h, h+40, h+80] if h else [99]*3)
    assert len(ticks)*14/M.FPS == 56
