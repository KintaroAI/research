"""Task 00237. Exercise the endpoint rule, paired controls and archived CPU measurements."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import duration_eval as A


def checkpoint(edge, food, passed, median, hits):
    def errors(n, shift=0):
        return dict(n=n, median=median+shift, within_two=hits-shift)
    return dict(mean_edge_rmse=edge, passed=passed, split=dict(discs=dict(food=dict(contrast_pct=food))),
                motion=dict(total=dict(reconstructed=errors(2048))),
                projection=dict(reconstructed=dict(all=errors(2048, 3), straight=errors(452, 2))))


def test_endpoint_only_with_separate_food_and_motion_changes():
    rows = {"40000": checkpoint(20., 34., True, 1., 140),
            "70000": checkpoint(10., 70., True, .1, 400),
            "80000": checkpoint(19., 39., True, .5, 135)}
    report = A.decision(rows)
    assert report["visibly_promising"] and report["edge_rmse_reduction_pct"] == 5
    assert report["food_gain_at_least_5pp"] and report["food_contrast_gain_pp"] == 5
    assert set(report["motion"]) == {"displacement", "projection_all", "projection_straight"}
    for change in report["motion"].values():
        assert change == dict(median_change=-.5, within_two_change=-5, median_improved=True,
                              within_two_improved=False)
    rows["80000"]["passed"] = False
    assert not A.decision(rows)["visibly_promising"] and A.decision(rows)["food_gain_at_least_5pp"]
    rows["80000"] = checkpoint(19.001, 38.999, True, 1., 140)
    report = A.decision(rows)
    assert not report["visibly_promising"] and not report["food_gain_at_least_5pp"]
    rows["80000"]["projection"]["reconstructed"]["straight"]["n"] -= 1
    with pytest.raises(ValueError, match="Unpaired"):
        A.decision(rows)


def test_motion_controls_and_pooled_subsets(monkeypatch):
    def errors(exam, tick):
        base = np.full((256, 2), float(exam-1000)/2000)
        return dict(stationary=base+3, original=base, reconstructed=base+int(tick == 40000))

    def projection(exam, tick):
        subset = np.zeros((256, 2), bool)
        subset[:113, 0] = True
        values = np.where(subset, 1., 4.)
        return subset, dict(original=values, reconstructed=values+.5)

    monkeypatch.setattr(A.O, "recording", lambda root, domain, name: A.O.E.EXAMS[name])
    monkeypatch.setattr(A.M, "errors", errors)
    monkeypatch.setattr(A.J, "project", projection)
    models = {40000: 40000, 80000: 80000}
    rows = {"40000": {}, "80000": {}}
    A.tracks(models, None, rows)
    for row in rows.values():
        motion = row["motion"]
        assert motion["total"]["original"]["n"] == 2048
        assert len(motion["runs"]) == 4 and motion["runs"]["3001"]["reconstructed"]["n"] == 512
        proj = row["projection"]["reconstructed"]
        assert proj["all"]["within_two"] == proj["straight"]["n"] == 452
        assert proj["other"]["n"] == 1596 and proj["other"]["within_two"] == 0
    assert rows["80000"]["motion"]["total"]["reconstructed"]["within_two"] == 2048
    assert rows["40000"]["motion"]["total"]["reconstructed"]["within_two"] == 512

    def changed(exam, tick):
        subset, errors = projection(exam, tick)
        if tick == 80000:
            subset[0] = subset[0, ::-1]
        return subset, errors

    # Same denominator, different tracks. Refuse to compare.
    monkeypatch.setattr(A.J, "project", changed)
    with pytest.raises(AssertionError):
        A.tracks(models, None, rows)


def test_tracker_receives_only_last_four_observations():
    class Model:
        def __init__(self):
            self.seen = []

        def codes(self, frames):
            self.seen.append(frames.numpy())
            return frames.float()/255

        def paint(self, pixels):
            return pixels

    model = Model()
    positions = np.zeros((1, 40, 2, 2))
    positions[0, :, 0] = np.stack([(np.arange(40)+44.5) % 64, np.full(40, 12.5)], axis=1)
    positions[0, :, 1] = np.stack([np.full(40, 33.5), 48.5-.1*np.arange(40)], axis=1)
    positions[0, 26:, 1, 0] -= 2
    y, x = np.indices((64, 64))
    frames = np.full((1, 40, 64, 64), 21, np.uint8)
    for i, pair in enumerate(positions[0]):
        for cx, cy in pair:
            frames[0, i, A.M.wrap(x+.5-cx)**2 + A.M.wrap(y+.5-cy)**2 <= 9.5**2] = 94
    exam = SimpleNamespace(frames=frames, state=dict(pos=positions), kinds=[0, 0],
                           regular=lambda: (np.array([0]), np.array([21])))
    errors = A.M.errors(exam, model)
    straight, future = A.J.project(exam, model)
    for seen in model.seen:
        np.testing.assert_array_equal(seen, frames[:, 18:22], strict=True)
    np.testing.assert_array_equal(straight, [[True, False]])
    np.testing.assert_array_equal(errors["original"], errors["reconstructed"])
    np.testing.assert_array_equal(future["original"], future["reconstructed"])
    assert errors["reconstructed"][0, 0] == 0 and future["reconstructed"][0, 0] == 0


def test_reference_tensors_and_all_followups(tmp_path):
    net = torch.nn.Linear(2, 1)
    net.cfg = dict(code=64)
    src = tmp_path / "vision_40000.pt"
    torch.save(dict(model=net.cfg, seed=1, tick=40000, state=net.state_dict()), src)
    A.source(tmp_path, net)
    with torch.no_grad():
        net.weight[0, 0] += .01
    with pytest.raises(AssertionError):
        A.source(tmp_path, net)
    width = tmp_path / "width"
    (width / "followup").mkdir(parents=True)
    prior = dict(text=dict(codec=A.digest(src)), mean_edge_rmse=13.)
    (width / "width.json").write_text(json.dumps(dict(widths={"64": prior})))
    row = dict(prior, text=dict(codec="new serialization"))
    for i, key in enumerate(("split", "projection", "motion")):
        row[key] = dict(value=i)
        (width / "followup" / f"{key}.json").write_text(json.dumps(row[key]))
    A.check_40k(tmp_path, width, row)
    for k in ("projection", "motion", "split", "mean_edge_rmse"):
        with pytest.raises(ValueError, match=k):
            A.check_40k(tmp_path, width, dict(row, **{k: -1}))
    src.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="digest"):
        A.check_40k(tmp_path, width, row)


def test_shared_scoring_uses_all_saves_and_only_training_text(monkeypatch, tmp_path):
    models = {t: torch.nn.Linear(1, 1) for t in A.D.SAVES}
    train = (np.arange(4200) % 65).astype(np.uint8)
    frames = A.P.render(train[:4096], 16)
    seen = []

    def check(model, cell, codes):
        assert cell == 16 and codes is train
        seen.append(model)
        row = dict(total=100, correct=95, clear_correct=93, clear=96)
        return dict(codec_paper_false_marks=int(model is models[60000]),
                    balanced=dict(total=row), prose=dict(total=row)), None

    def reconstruct(model, x, phase):
        np.testing.assert_array_equal(x, frames, strict=True)
        assert phase == 0
        return x

    def moving(models, path):
        return ({t: dict(objects_pass=t != 70000) for t in models},
                {t: dict(court=dict(edge_rmse=1.), discs=dict(edge_rmse=5.)) for t in models})

    for tick in A.D.SAVES:
        (tmp_path / f"vision_{tick}.pt").write_bytes(str(tick).encode())
    monkeypatch.setattr(A.P, "corpus", lambda split, path: train if split == "train" else None)
    monkeypatch.setattr(A.P, "check", check)
    monkeypatch.setattr(A.P, "reconstruct", reconstruct)
    monkeypatch.setattr(A.W, "moving", moving)
    monkeypatch.setattr(A.W, "check_reference", lambda *args: None)
    monkeypatch.setattr(A.S, "letters", lambda net, path, edge: dict(new=edge))
    monkeypatch.setattr(A.S, "discs", lambda net, path, edge: (dict(food=dict(contrast_pct=35.)), {}))
    rows = A.quality(tmp_path, tmp_path, models, None, tmp_path)
    assert seen == list(models.values())
    assert list(rows) == ["40000", "50000", "60000", "70000", "80000"]
    assert [k for k, row in rows.items() if not row["passed"]] == ["60000", "70000"]
    for row in rows.values():
        assert row["mean_edge_rmse"] == 2 and row["edges"]["text"]["clips"] == 1024
        assert row["text"]["prose"]["accuracy"] == .95 and row["text"]["prose"]["clear_accuracy"] == .93
