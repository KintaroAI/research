"""Task 00219. Check past-only selection, all-path forecasts and Orbit observations."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import recruit_forecast as R


def test_three_way_choice_uses_only_observed_frames(monkeypatch):
    e, s = np.arange(4), np.arange(32, 36)
    frames = np.full((4, 40, 64, 64), 255, np.uint8)
    for i, tick in enumerate(s):
        frames[i, tick-31:tick-7] = np.arange(24)[:, None, None]
        frames[i, tick-7:tick+1] = [0, 100, 255, 50][i]
    exam = SimpleNamespace(regular=lambda: (e, s), frames=frames)

    def dream(context, n, colour):
        assert n == 8 and context.shape[1:] == (24, 64, 64)
        np.testing.assert_array_equal(context[:, :, 0, 0].numpy(), np.tile(np.arange(24), (len(context), 1)))
        return torch.full_like(context[:, :n], colour)

    def make(colour):
        return SimpleNamespace(model=SimpleNamespace(dream=lambda x, h: dream(x, h, colour)))

    models = dict(zip(R.ROUTES, map(make, [0, 100, 255])))
    monkeypatch.setattr(R, "BATCH", 3)
    choice, error = R.classify(models, exam)
    assert choice.tolist() == [0, 1, 2, 0]
    assert error.dtype == np.int64 and error[0, 2] == 8*64**2*255**2
    for i, tick in enumerate(s):
        frames[i, tick+1:] = 0
    got, squared = R.classify(models, exam)
    np.testing.assert_array_equal(choice, got)
    np.testing.assert_array_equal(error, squared)


def test_square_disappearance_and_copy(monkeypatch):
    e, s = np.array([0, 1]), np.array([64, 63])
    centres = np.tile([32, 30], (2, 100, 1))
    centres[1, 70:, 0] += 3
    exam = SimpleNamespace(seed=1001, T=100, regular=lambda: (e, s), centres=centres,
                           frames=R.orbit._paint(centres))
    copied = R.measure(R.score_orbit(None, exam), "orbit")
    assert copied["square"] == [.5]*3 and copied["lost"] == [0.]*3
    assert (copied["rmse"] > 0).all()

    def dreams(model, exam, e, s, horizon, warm):
        assert warm == 64 and horizon == 32
        frames = exam.frames[e[:, None], s[:, None] + np.arange(1, horizon+1)].copy()
        frames[:, 15] = 0
        return frames, None

    monkeypatch.setattr(R.E.W, "dreams", dreams)
    result = R.measure(R.score_orbit(object(), exam), "orbit")
    assert result["square"] == [1., 0., 1.] and result["lost"] == [0., 1., 0.]
    np.testing.assert_array_equal(result["n"], [2, 2, 2])
    assert result["rmse"][0] == result["rmse"][2] == 0 < result["rmse"][1]


def fixture(domain, value):
    kinds = np.repeat(R.KINDS[domain], 2 if domain == "discs" else 1)
    shape = len(kinds), 256, 3
    data = dict(e=np.repeat(np.arange(16), 16), s=np.tile(R.E.W.STARTS, 16),
                kinds=kinds, ticks=R.TICKS, dist=np.full(shape, value*2.),
                found=np.full(shape, value != 1), sq=np.full((256, 3), value*4096.))
    if domain == "discs":
        data.update(cdist=data["dist"], cfound=data["found"], area=np.ones(shape))
    return data


@pytest.mark.parametrize("run", ["Base_s1", "Known_s1", "Hunger_s2", "Plain_s1"])
def test_records_routing_resume_and_tamper(monkeypatch, tmp_path, run):
    step = R.steps(run)[0]
    monkeypatch.setattr(R, "steps", lambda _: (step,))
    monkeypatch.setattr(R.E, "EXAMS", {"work": 1001})
    marks = {d: {"work": d} for d in R.ROUTES}
    monkeypatch.setattr(R, "exam_for", lambda d, _: SimpleNamespace(domain=d, regular=lambda: (range(256),)))
    monkeypatch.setattr(R.E, "fingerprint", lambda exam: exam.domain)
    monkeypatch.setattr(R, "adapter", lambda *args: SimpleNamespace(route=args[-1], close=lambda: None))
    calls = []

    def score(model, exam):
        value = 3 if model is None else R.ROUTES.index(model.route)
        calls.append((exam.domain, value))
        return fixture(exam.domain, value)

    error = np.tile([[0, 1, 2], [2, 1, 0], [1, 0, 0], [0, 0, 0]], (64, 1)).astype(np.int64)
    monkeypatch.setattr(R, "classify", lambda *args: (error.argmin(1).astype(np.int8), error))
    monkeypatch.setattr(R, "score_orbit", score)
    monkeypatch.setattr(R.C, "score", score)
    (tmp_path / f"{run}.status").write_text("1")
    for route in R.ROUTES:
        folder = tmp_path / run / route
        folder.mkdir(parents=True)
        (folder / f"ckpt_{step:08d}.pt").write_bytes(route.encode())
        if route == "discs":
            with pytest.raises(RuntimeError, match="missing"):
                R.evaluate(tmp_path, run, marks, follow=True)
    R.evaluate(tmp_path, run, marks, follow=True)
    R.evaluate(tmp_path, run, marks)
    assert len(calls) == len(set(calls)) == 10
    for d in R.ROUTES:
        data, choice, saved = R.load(tmp_path, run, step, d, "work", marks)
        np.testing.assert_array_equal(saved, error)
        np.testing.assert_array_equal(choice, np.tile([0, 2, 1, 0], 64))
        assert data["known"] is data[d]
        key = "known" if run.startswith(("Base", "Known")) else "automatic"
        assert data["selected"] is data[key]
        for i, route in enumerate(R.ROUTES):
            rows = choice == i
            np.testing.assert_array_equal(data["automatic"]["sq"][rows], data[route]["sq"][rows])
            np.testing.assert_array_equal(data["automatic"]["found"][:, rows], data[route]["found"][:, rows])
        assert ("copy" in data) == (d == "orbit")
    path = tmp_path / "exams" / "orbit" / "work" / f"{run}_{step}"
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz")) as f:
        arrays = dict(f)
    arrays["choice"][0] = 1
    R.E.save(path, arrays, meta)
    with pytest.raises(AssertionError):
        R.evaluate(tmp_path, run, marks)


def test_reader_accepts_trainer_checkpoints(tmp_path):
    """Use the full saved configuration, including defaults absent from the overrides."""
    import recruit_model as M

    M.prepare(tmp_path)
    model = M.C.L.Model(M.C.MODEL)
    ids, mask = M.load_mask(tmp_path, model)
    trainer = M.Trainer(model, ids, graph=False)
    run = tmp_path / "Base_s1"
    for route in R.ROUTES:
        (run / route).mkdir(parents=True)
    info = dict(seed=1, rule="Base", config=dict(model=model.cfg), mask_sha256=mask)
    (run / "info.json").write_text(json.dumps(info))
    trainer.write(run, R.BRANCH, mask)
    for i, route in enumerate(R.ROUTES):
        reader = R.adapter(tmp_path, run.name, R.BRANCH, route)
        trainer.activate(i)
        for saved, expected in zip(reader.model.parameters(), model.parameters(), strict=True):
            assert torch.equal(saved, expected)
        reader.close()
