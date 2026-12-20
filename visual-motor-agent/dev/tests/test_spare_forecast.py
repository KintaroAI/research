"""Task 00220. Check CPU checkpoint layout, registered selectors and archived choices."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import recruit_forecast as R
import spare_forecast as S
import spare_model as M
from test_recruit_forecast import fixture


@torch.no_grad()
def test_spare_uses_a_coordinates_and_its_own_weights(tmp_path):
    M.prepare(tmp_path)
    model = M.C.L.Model(M.C.MODEL)
    mask, digest = M.load_mask(tmp_path, model)
    trainer = M.Trainer(model, mask, graph=False)
    run = tmp_path / "Base_s2"
    for i, route in enumerate(S.ROUTES):
        (run / route).mkdir(parents=True)
        trainer.halves[i].weight.fill_(i+1)
    trainer.write(run, S.BRANCH, digest)
    info = dict(seed=2, rule="Base", config=dict(model=model.cfg), mask_sha256=digest)
    path = run / "info.json"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Wrong training run"):
        S.adapter(tmp_path, run.name, S.BRANCH, "orbit")
    path.write_text(json.dumps(dict(info, layout="spare")))
    with pytest.raises(ValueError, match="Wrong training run"):
        R.adapter(tmp_path, run.name, S.BRANCH, "court")
    for i, route in enumerate(S.ROUTES):
        reader = S.adapter(tmp_path, run.name, S.BRANCH, route)
        weights = torch.nn.utils.parameters_to_vector(reader.model.parameters()).numpy()
        np.testing.assert_array_equal(weights, (i+1) * (~mask if i == 1 else mask))
        reader.close()

    # A checkpoint containing B's values under C's name must fail even when
    # the route and the partition hash in its header both look right.
    checkpoint = f"ckpt_{S.BRANCH:08d}.pt"
    saved = torch.load(run / "discs" / checkpoint, weights_only=True)
    torch.save(dict(saved, domain="orbit"), run / "orbit" / checkpoint)
    with pytest.raises(ValueError, match="effective weights"):
        S.adapter(tmp_path, run.name, S.BRANCH, "orbit")


@pytest.mark.parametrize("run", ["Base_s1", "Known_s2", "Plain_s1", "Novel_s2"])
def test_spare_records_and_selectors(tmp_path, monkeypatch, run):
    steps = S.steps(run)
    assert steps == ((240000,) if run.startswith("Base") else S.CHECKPOINTS)
    step = steps[0]
    marks = {d: {"work": d} for d in S.ROUTES}
    monkeypatch.setattr(S, "steps", lambda _: (step,))
    monkeypatch.setattr(S.E, "EXAMS", {"work": 1001})
    monkeypatch.setattr(S, "adapter", lambda *args: SimpleNamespace(route=args[-1], close=lambda: None))
    monkeypatch.setattr(R, "exam_for", lambda d, _: SimpleNamespace(domain=d, regular=lambda: (range(256),)))
    monkeypatch.setattr(S.E, "fingerprint", lambda exam: exam.domain)
    error = np.tile([[1, 1, 1], [5, 2, 2], [7, 8, 0], [9, 9, 1]], (64, 1)).astype(np.int64)
    monkeypatch.setattr(R, "classify", lambda *_: (error.argmin(1).astype(np.int8), error))

    def score(reader, exam):
        return fixture(exam.domain, 3 if reader is None else S.ROUTES.index(reader.route))

    monkeypatch.setattr(R, "score_orbit", score)
    monkeypatch.setattr(S.C, "score", score)
    for d in S.ROUTES:
        folder = tmp_path / run / d
        folder.mkdir(parents=True)
        (folder / f"ckpt_{step:08d}.pt").write_bytes(d.encode())
    S.evaluate(tmp_path, run, marks, follow=True)
    for domain in S.ROUTES:
        args = tmp_path, run, step, domain, "work", marks
        raw, choice, _ = S.load(*args)
        np.testing.assert_array_equal(choice, np.tile([0, 1, 2, 2], 64))
        assert raw["selected"] is raw["known" if run.startswith(("Known", "Base")) else "automatic"]
        assert raw["known"] is raw[domain]
        path, meta = S.record(*args, S.digests(tmp_path, run, step))
        assert meta["mask_sha256"] == M.MASK_HASH != R.MASK_HASH
        assert (meta["rule"], meta["training_seed"]) == S.SPECS[run]
        assert S.E.complete(path, meta)
        if run in R.SPECS:
            with pytest.raises(ValueError, match="Existing record differs"):
                R.load(*args)


def test_spare_schedule_and_rules():
    assert set(S.SPECS) == {f"{rule}_s{s}" for s in (1, 2) for rule in ("Base", "Known", "Plain", "Novel")}
    assert sum(len(S.steps(r)) for r in S.SPECS) == 50
    assert "Hunger_s1" in R.SPECS and "Novel_s1" not in R.SPECS
    with pytest.raises(ValueError, match="checkpoint"):
        S.record(None, "Novel_s1", S.BRANCH, "orbit", "work", {}, [])
