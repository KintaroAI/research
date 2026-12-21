"""CPU-only checks of frozen generation, paired letter offsets and archived readings."""
import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import folio_eval as F
from printed_baselines import predictions
from world.printed_world import render


class Codec:
    """An exact round trip, grouping consecutive frames in fours."""
    @staticmethod
    def codes(frames):
        assert torch.is_inference_mode_enabled()
        return frames.reshape(len(frames), -1, 4, 64, 64).float()/255.

    @staticmethod
    def paint(z):
        return z.reshape(len(z), -1, 64, 64)


def test_joint_predictions_use_only_six_codes_and_their_own_continuation():
    histories = []

    def ahead(z):
        histories.append(z[0, :, 0, 0, 0].tolist())
        step = torch.tensor([4., 8.]).view(1, 2, 1, 1, 1)
        return step / 255.

    frames = torch.arange(24, dtype=torch.uint8)[None, :, None, None].expand(2, 24, 64, 64)
    predictor = SimpleNamespace(ahead_block=ahead)
    images = F.pixels(Codec, frames, predictor)
    assert images.shape == (2, 32, 64, 64) and images.dtype == torch.uint8
    assert images[0, :, 0, 0].tolist() == list(range(24, 56))
    np.testing.assert_allclose(np.array(histories)*255, [np.arange(i, i+24, 4) for i in (0, 8, 16, 24)],
                               rtol=0, atol=1e-5)
    with pytest.raises(ValueError, match="24 input"):
        F.pixels(Codec, images, predictor)
    bad = SimpleNamespace(ahead_block=lambda z: z[:, :2]*torch.nan)
    with pytest.raises(ValueError, match="decoded"):
        F.pixels(Codec, frames, bad)


def synthetic(arm, path):
    rows, width = 3, F.D.WIDTH[arm]
    starts = np.array([384, 386, 399])
    val = (np.arange(1000) % F.BLANK).astype(np.uint8)
    ids = val[starts[:, None]+np.arange(-24*width, 32*width)]
    if width == 1:
        # Char histories can begin mid-page. Offset 384 starts the next page.
        frames = render(val, 16)[starts[:, None]+np.arange(-24, 32)]
        cells = ((starts[:, None]+np.arange(32)) % 16)[..., None]
    else:
        frames = F.D.pages(ids.ravel()).reshape(rows, 56, 64, 64)
        cells = np.tile(np.arange(16), (rows, 32, 1))
    return dict(history=frames[:, :24], future=frames[:, 24:], truth=ids[:, -32*width:].reshape(rows, 32, width),
                cells=cells, starts=starts, last=val[starts-1], recordings=np.array([1001, 3001, 3002]))


@pytest.mark.parametrize("arm", ["Char", "Page"])
def test_copy_bigram_and_multi_cell_reader(arm, monkeypatch):
    monkeypatch.setattr(F, "BATCH", 2)
    data = synthetic(arm, None)
    ids, flags = F.decode(data["future"], data["cells"])
    np.testing.assert_array_equal(ids, data["truth"], strict=True)
    assert flags.all()
    train = np.tile([10, 11, 12, 10, 13, 14, 11, 12], 18).astype(np.uint8)
    data["last"] = np.uint8([10, 12, 64])  # Include an unseen conditional row.
    answers = {k: (x, clear) for k, x, clear in F.baselines(train, data)}
    controls = predictions(train, data["last"][:, None], np.arange(1, ids.shape[1]*ids.shape[2]+1))
    for key, expected in controls.items():
        labels, clear = answers[key]
        assert labels.dtype == np.uint8 and clear.dtype == bool and clear.all()
        np.testing.assert_array_equal(labels.reshape(3, -1), expected)
    copied, clear = answers["copy"]
    for i, cell in enumerate(data["cells"]):
        images = np.broadcast_to(data["history"][i, -1], (cell.size, 64, 64))
        guess, flag = F.read(images, cell.ravel(), 16)
        np.testing.assert_array_equal(copied[i], guess.reshape(cell.shape))
        np.testing.assert_array_equal(clear[i], flag.reshape(cell.shape))


def test_pooled_positions_and_whole_frame_counts():
    truth = np.full((2, 32, 16), 4, np.uint8)
    truth[0, 0, :2] = F.WHITESPACE
    ids = truth.copy()
    ids[0, 0, 3] = F.BLANK
    ids[1, 1, 0] = 5
    clear = ids != F.BLANK
    clear[1, 0, 2] = False
    summary = F.score(truth, ids, clear)
    positions, frames = summary["characters"], summary["frames"]
    assert positions["4"]["correct"] == 1 and positions["4"]["blank"] == 1
    assert positions["16"]["correct"] == 2 and positions["32"]["correct"] == 2
    assert positions["first_16"]["total"] == 32 and positions["first_32"]["correct"] == 62
    assert frames["1"] == dict(total=32, correct=31, clear_correct=30, nonspace=30, nonspace_correct=29,
                               nonspace_clear_correct=28, blank=1, clear=30, frame_total=2, frame_correct=1,
                               frame_clear=0, frame_clear_correct=0)
    assert frames["2"]["frame_clear"] == 2 and frames["2"]["frame_correct"] == 1
    assert frames["first_8"]["frame_total"] == 16 and frames["first_8"]["frame_clear_correct"] == 13
    assert frames["first_8"]["total"] == 256 and frames["first_8"]["correct"] == 254


def test_optics_then_forecasts_reuse_and_verify_read_only(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "ROWS", 3)
    monkeypatch.setattr(F, "BATCH", 2)
    monkeypatch.setattr(F.D, "exam", synthetic)
    monkeypatch.setattr(F, "characters", lambda split, path: np.arange(65, dtype=np.uint8))
    monkeypatch.setattr(F.shared_vision, "load", lambda device, folder: Codec)
    restored = []

    def restore(out, arm, tick, vision, device):
        assert device == "cpu"
        restored.append((arm, tick))
        return Codec, SimpleNamespace(ahead_block=lambda z: torch.zeros_like(z[:, :2]))

    monkeypatch.setitem(sys.modules, "folio_train", SimpleNamespace(restore=restore))
    for arm in F.D.ARMS:
        (tmp_path / arm).mkdir()
        F.evaluate(tmp_path, arm, None, None, optical_only=True, device="cpu")
    optical = F.tables(tmp_path, None, optical_only=True)
    assert not restored and optical["saves"] == []
    for arm in F.D.ARMS:
        folder = tmp_path / arm
        assert optical["arms"][arm]["optical"]["frames"]["1"]["frame_clear_correct"] == 3
        info = folder / "info.json"
        info.write_text(json.dumps(dict(history_sha256="changed")))
        with pytest.raises(ValueError, match="histories"):
            F.evaluate(tmp_path, arm, None, None, device="cpu")
        hashes = {k+"_sha256": hashlib.sha256(synthetic(arm, None)[k].tobytes()).hexdigest()
                  for k in ("history", "future")}
        assert json.loads((folder / "exam.json").read_text()) == hashes
        info.write_text(json.dumps(dict(history_sha256=hashes["history_sha256"])))
        F.evaluate(tmp_path, arm, None, None, device="cpu")
    assert restored == [(arm, t) for arm in F.D.ARMS for t in F.D.SAVES]
    full = F.tables(tmp_path, None)
    assert full == json.loads((tmp_path / "summary.json").read_text())
    for arm in F.D.ARMS:
        assert full["arms"][arm]["optical"] == optical["arms"][arm]["optical"]
        assert full["arms"][arm]["forecast_48000"]["frames"]["first_8"]["total"] == 24*F.D.WIDTH[arm]
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
    for arm in F.D.ARMS:
        F.evaluate(tmp_path, arm, None, None, verify=True, device="cpu")
    assert F.tables(tmp_path, None, verify=True) == full
    assert before == {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}

    # Corruption cannot be silently replaced on a subsequent run.
    changed = tmp_path / "Page/forecast_0.npy"
    x = np.load(changed)
    x[0, 1, 2, 3] ^= 1
    np.save(changed, x)
    with pytest.raises(ValueError, match="Different archived"):
        F.evaluate(tmp_path, "Page", None, None, device="cpu")
    np.testing.assert_array_equal(np.load(changed), x, strict=True)
    with pytest.raises(FileNotFoundError):
        F.archive(tmp_path / "missing.npy", x, True)


def test_tables_require_matched_origins(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "ROWS", 3)
    monkeypatch.setattr(F, "characters", lambda split, path: None)
    monkeypatch.setattr(F, "readings", lambda *args: {})

    def different(arm, corpus):
        data = synthetic(arm, corpus)
        if arm == "Page":
            data["starts"][1] += 1
        return data

    monkeypatch.setattr(F.D, "exam", different)
    for arm in F.D.ARMS:
        (tmp_path / arm).mkdir()
    with pytest.raises(ValueError, match="Unpaired"):
        F.tables(tmp_path, None, optical_only=True)
