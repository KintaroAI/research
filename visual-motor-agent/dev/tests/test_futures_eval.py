"""Exact weighted scores, target coverage and sampled futures for task 00203."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import futures_eval as E
import futures_wm as M
import latent_wm as L


def model(objective="winner"):
    torch.manual_seed(11)
    m = M.Model(dict(objective=objective, clip=4, window=32, block=8, tokens=16, joint=1,
                     depth=4, code=8, d_model=32, layers=1, heads=2, wide=1))
    torch.nn.init.normal_(m.predictor.out.weight, std=.03)
    return m.eval()


@pytest.mark.parametrize("check", [False, True])
def test_exact_weighted_score_and_independent_draws_include_equal_branches(check):
    predictions = np.broadcast_to(np.uint8([0, 10, 20])[None, :, None, None], (1, 3, 64, 64))
    logits = np.log([[.50, .25, .25]]) + 900
    truth = np.full((1, 64, 64), 5, np.uint8)
    scores = E.image_scores(predictions, logits, truth, check)
    assert scores == pytest.approx(dict(expected=7.5, diversity=8.75, energy=3.125,
                                        confidence=.5, collapsed=0, white=0))
    perm = [1, 2, 0]
    reordered = E.image_scores(predictions[:, perm], logits[:, perm], truth, check)
    assert reordered == pytest.approx(scores)


def test_identical_images_and_per_start_distances():
    truth = np.zeros((2, 64, 64), np.uint8)
    images = np.zeros((2, 3, 64, 64), np.uint8)
    images[1, :, 0, 0] = 255
    for check in (False, True):
        result = E.image_scores(images, np.zeros((2, 3)), truth, check)
        assert result["expected"] == pytest.approx(255 / 64 / 2)
        assert result["energy"] == result["expected"]
        assert result["collapsed"] == 1 and result["diversity"] == 0
        assert result["white"] == 1 / (2 * 4096)
    with pytest.raises(ValueError):
        E.image_scores(images, np.full((2, 3), np.nan), truth)


class Exam:
    """The court ball is absent at the second start. The discs are always present."""
    def __init__(self, world, seed):
        self.world, self.seed = world, seed
        self.frames = np.random.default_rng(seed).integers(256, size=(3, 35, 64, 64), dtype=np.uint8)

    def regular(self):
        return np.arange(3), np.arange(23, 26)

    def things(self, e, t):
        np.testing.assert_array_equal(t, e + 31)
        objects = []
        for x in ((14,) if self.world == "court" else (14, 46)):
            shape = np.zeros((len(e), 64, 64), bool)
            shape[:, 30, x] = True
            ok = e != 1 if self.world == "court" else np.ones(len(e), bool)
            objects.append(dict(kind=E.TARGET[self.world], ok=ok, paint=255, B=np.zeros_like(shape),
                                shape=shape, paintable=np.ones((64, 64), bool), wrap=False, axis="xy"))
        return objects


@pytest.mark.parametrize("check", [False, True])
def test_oracle_can_cover_different_objects_on_different_branches(check):
    images = np.zeros((3, 3, 64, 64), np.uint8)
    images[:, 0, 30, 14] = 255
    images[:, 1, 30, 48] = 255  # exactly two pixels off
    images[:, 2, 30, 17] = 255  # three pixels off
    logits = np.eye(3)
    for world in ("discs", "court"):
        exam = Exam(world, 1001)
        result = E.positions(exam, E.TARGET[world], *exam.regular(), images, logits, check)
        assert result == dict(n=6, top=2/6, coverage=1) if world == "discs" else result == dict(n=2, top=.5, coverage=1)
        missing = E.positions(exam, E.TARGET[world], *exam.regular(), images * 0, logits, check)
        assert missing["coverage"] == missing["top"] == 0


@pytest.mark.parametrize("check", [False, True])
def test_reduction_is_on_paired_means_and_requires_shared_exams(check):
    a = np.full((4, 2, 6), 100.)
    w = a.copy()
    w[:3, 0] = 97
    w[1:, 1] = 97
    assert E.comparison(a, w, check)["verdict"] == "unresolved"
    w[0, 1] = 97
    assert E.comparison(a, w, check)["verdict"] == "ahead"
    assert E.comparison(a, 200 - w, check)["verdict"] == "behind"
    a[..., 0] = 200
    w = a.copy()
    w[..., 0] -= 24
    result = E.comparison(a, w, check)
    assert result["verdict"] == "ahead"
    assert result["omissions"] == ["unresolved"] + ["ahead"] * 5
    np.testing.assert_allclose(result["mean"], [24/700, 24/700])


@torch.inference_mode()
def test_all_branches_and_sampled_path_generator():
    m = model()
    x = torch.randint(256, (2, 24, 64, 64), dtype=torch.uint8)
    pred, logit = E.candidates(m, x)
    z, raw = m.candidates(m.codes(x))
    expected = (255 * m.paint(z.flatten(0, 1))[:, -1]).round().byte().reshape(2, 3, 64, 64)
    np.testing.assert_array_equal(pred, expected.numpy())
    np.testing.assert_array_equal(logit, raw.numpy())
    np.testing.assert_array_equal(pred[np.arange(2), logit.argmax(1)], m.dream(x, 8)[:, -1].numpy())
    rng = torch.get_rng_state()
    movie = E.paths(m, x, 13)
    assert torch.equal(torch.get_rng_state(), rng)
    assert movie.shape == (2, 4, 100, 64, 64)
    np.testing.assert_array_equal(movie[:, 0], m.dream(x, 100).numpy())
    np.testing.assert_array_equal(movie, E.paths(m, x, 13))
    assert not np.array_equal(movie[:, 1], movie[:, 2])
    assert not np.array_equal(movie[:, 1:], E.paths(m, x, 60)[:, 1:])


def test_archive_recount_resume_and_corruption(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "recording", lambda world, name: Exam(world, E.EXAMS[name]))
    monkeypatch.setattr(E.V, "write_mp4", lambda *args, **kwargs: 0)
    for world in E.TARGET:
        for arm in E.ARMS:
            m = model(arm.lower())
            for seed in E.SEEDS:
                folder = tmp_path / world / f"{arm}_s{seed}"
                folder.mkdir(parents=True)
                cfg = dict(model=m.cfg, env=E.ENVIRONMENTS[world], online=dict(steps=60000))
                (folder / "info.json").write_text(json.dumps(dict(config=cfg, seed=seed)))
                for t in E.STEPS:
                    L.save(m, folder / f"ckpt_{t:08d}.pt")
    E.run(tmp_path)
    with np.load(tmp_path / "futures.npz") as results:
        assert results["court_Average_n"].shape == (4, 2, 6)
        assert (results["court_Average_n"] == 2).all()
        assert (results["discs_Winner_n"] == 6).all()
    monkeypatch.setattr(M, "load", lambda *args, **kwargs: pytest.fail("Reused records must skip inference"))
    E.run(tmp_path)
    E.run(tmp_path, check=True)
    path = tmp_path / "futures_decisions.json"
    decisions = json.loads(path.read_text())
    decisions["court"]["omissions"][2] = "changed"
    path.write_text(json.dumps(decisions))
    with pytest.raises(AssertionError):
        E.run(tmp_path, check=True)
    base = tmp_path / "discs" / "futures" / "work" / "Average_s1_35000.npz"
    base.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Record does not match"):
        E.run(tmp_path, check=True)
