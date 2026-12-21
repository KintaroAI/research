"""CPU checks for frozen checkpoint teams, leader ablations and resumable scoring."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

import challenge_eval as A


class Codec:
    def codes(self, pixels):
        return pixels[:, 3::4, 0, 0].float()[:, :, None, None, None]/255

    def paint(self, codes):
        return codes[:, :, 0].repeat_interleave(4, dim=1).expand(-1, -1, 64, 64)


class Offset(nn.Module):
    def __init__(self, amount=0):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([float(amount)]))
        self.histories = []

    def ahead_block(self, history):
        self.histories.append(history.clone())
        return torch.ones_like(history[:, :2])*self.weight/255


def test_average_before_decoding_and_feed_back_only_team_codes():
    class Square(Codec):
        def paint(self, codes):
            return (super().paint(codes)*255).square()/255

    history = torch.ones(2, 6, 1, 1, 1)/255
    team = [Offset(i) for i in (3, 1, 5)]
    for count, change in ((3, 3), (2, 2)):
        result = A.predict(Square(), team[:count], history)
        expected = (1 + torch.arange(1, 5)*change).square().repeat_interleave(8)
        assert torch.equal(result[:, :, 0, 0], expected.expand(2, 32))
        for model in team[:count]:
            for j, seen in enumerate(model.histories[-4:]):
                assert torch.all((seen[:, -1]*255).round() == 1+j*change)
    assert [len(m.histories) for m in team] == [8, 8, 4]
    assert torch.equal(history, torch.ones_like(history)/255)
    with pytest.raises(ValueError):
        A.predict(Codec(), team[:1], history)
    with pytest.raises(ValueError, match="Non-finite"):
        A.predict(Codec(), [Offset(), Offset(float("nan"))], history)


def checkpoint(arm, seed, tick):
    active = torch.tensor([7, 11, 3] if tick == 0 else [4, 8, 3])
    updates = tick//500*469
    steps = torch.full((20,), 5628 if arm.startswith("Warm") else 0)
    steps[active] += updates
    return dict(arm=arm, seed=seed, tick=tick, updates=updates, base_sha256="dense",
                weights=torch.arange(20, dtype=torch.float32)[:, None], active=active, steps=steps)


@pytest.mark.parametrize("arm", ["Warm", "Cold", "WarmRandom", "ColdRandom"])
def test_only_ranked_models_loaded_and_private_steps_checked(tmp_path, arm):
    team = [Offset() for _ in range(3)]
    record = checkpoint(arm, 1, 0)
    path = tmp_path / "0.pt"
    torch.save(record, path)
    assert A.load_team(tmp_path, arm, 1, 0, "dense", team) == [7, 11, 3]
    assert [int(m.weight.item()) for m in team] == [7, 11, 3]
    for bad in (dict(base_sha256="wrong"), dict(steps=record["steps"]+1), dict(active=torch.tensor([5, 5, 6])),
                dict(active=torch.tensor([3, 4, 20])), dict(weights=record["weights"][:-1]), dict(seed=2)):
        torch.save(dict(record, **bad), path)
        with pytest.raises(ValueError):
            A.load_team(tmp_path, arm, 1, 0, "dense", team)


@pytest.mark.parametrize("arm,seed", [("Warm", 1), ("ColdRandom", 2)])
def test_both_phases_recover_partial_outputs_and_verify_via_symlink(tmp_path, monkeypatch, arm, seed):
    assert A.ENDS[60000] == (0, 1000, 5000, 10000, 20000, *range(35000, 60001, 5000))
    assert A.ENDS[420000] == (120000, 240000, 360000, *range(395000, 420001, 5000))
    monkeypatch.setattr(A.T, "STARTS", 2)
    monkeypatch.setattr(A.E, "observed", lambda e: e.frames)
    monkeypatch.setattr(A.E.S, "score", lambda x, *args: dict(hit=x[:, :, 0, 0]))

    def exam(r, p):
        return SimpleNamespace(seed=r, perm=p, frames=np.full((2, 24, 64, 64), r % 17+p, np.uint8))

    def initial(previous, name, train_seed, device):
        assert name == "Solo" and train_seed == seed and device == "cpu"
        return Codec(), Offset(), None, "dense"

    monkeypatch.setattr(A.E.W, "exam", exam)
    monkeypatch.setattr(A.M, "initial", initial)
    ref = tmp_path / f"Dense_s{seed}"
    ref.mkdir()
    inputs = [A.E.T.C.T.digest(exam(r, p).frames) for r in A.E.W.OPEN_SEEDS for p in range(6)]
    (ref / "exam.json").write_text(json.dumps(dict(inputs=inputs)))
    folder = tmp_path / f"{arm}_s{seed}"
    folder.mkdir()
    mirror = tmp_path / "linked"
    mirror.mkdir()
    (mirror / folder.name).symlink_to(folder, target_is_directory=True)
    torch.save(checkpoint(arm, seed, 0), folder / "0.pt")
    with pytest.raises(FileNotFoundError):
        A.evaluate(tmp_path, tmp_path, arm, seed, 60000, device="cpu")
    assert not (folder / "verify_60000.json").exists()
    first = folder / "forecast_0.npz"
    modified = first.stat().st_mtime_ns
    for end, ticks in A.ENDS.items():
        for t in ticks:
            if t:
                torch.save(checkpoint(arm, seed, t), folder / f"{t}.pt")
        A.evaluate(tmp_path, tmp_path, arm, seed, end, device="cpu")
        A.evaluate(mirror, tmp_path, arm, seed, end, verify=True, device="cpu")
        with pytest.raises(FileExistsError):
            A.evaluate(tmp_path, tmp_path, arm, seed, end, device="cpu")
        meta = json.loads((folder / f"verify_{end}.json").read_text())
        assert meta["ticks"] == list(ticks)
        assert meta["active"] == {str(t): checkpoint(arm, seed, t)["active"].tolist() for t in ticks}
        assert meta["leaders"] == [end]
        observed = np.arange(6)[None, :, None, None] + (np.array(A.E.W.OPEN_SEEDS) % 17)[:, None, None, None]
        for t in ticks:
            with np.load(folder / f"forecast_{t}.npz") as data:
                expected = observed + np.array([1, 2, 4])*(7 if t == 0 else 5)
                np.testing.assert_array_equal(data["hit"], np.repeat(expected, 2, axis=2))
                movie = folder / f"movie_{t}.npy"
                assert movie.exists() == (seed == 1 and t in (0, 10000, 60000, 420000))
                if movie.exists():
                    np.testing.assert_array_equal(np.load(movie)[:, [7, 15, 31]], data["images"][0, 3])
        with np.load(folder / f"leaders_{end}.npz") as data:
            np.testing.assert_array_equal(data["hit"], np.repeat(observed + [6, 12, 24], 2, axis=2))
    assert first.stat().st_mtime_ns == modified
    assert {p.name for p in folder.glob("leaders_*.npz")} == {"leaders_60000.npz", "leaders_420000.npz"}


def test_interrupted_phase_rejects_changed_metrics_even_if_pixels_match(tmp_path, monkeypatch):
    path = tmp_path / "forecast_0.npz"
    exams = [SimpleNamespace(perm=p) for _ in range(4) for p in range(6)]
    images = [np.zeros((1, 3, 64, 64), np.uint8)]*24
    monkeypatch.setattr(A.E.S, "score", lambda *args: dict(hit=np.ones(1, bool)))
    A.archive(path, images, exams, False)
    monkeypatch.setattr(A.E.S, "score", lambda *args: dict(hit=np.zeros(1, bool)))
    for verify in (False, True):
        with pytest.raises(AssertionError):
            A.archive(path, images, exams, verify)
    with np.load(path) as data:
        assert data["hit"].all()
