"""Task 00421. CPU-only tests of the reordered sequence and all four update rules."""
import hashlib
import json
from unittest.mock import patch

import numpy as np
import pytest
import torch

import longabsence as train
import longabsence_check as check
import writebudget_check


def test_independent_schedule():
    assert train.ARMS == check.ARMS
    assert train.RATES == check.RATES
    assert train.BUDGETS == check.BUDGET
    assert train.SAVES == check.SAVES and len(check.SAVES) == 41
    assert train.AUDIT == check.AUDIT and len(check.AUDIT) == 10
    assert train.FRAMES == check.FRAMES
    assert train.END == check.END == 400_000
    assert check.REPLAY == (32, 100001, 200001, 300001, 400000)
    assert len(set(check.SAVES[1:]) | (set(check.AUDIT)-{31})) == 45


def test_windows_take_31_previous_frames_at_switches(monkeypatch):
    # Unique frame IDs expose even one-tick shifts or reordering within a visit.
    ids = np.arange(1_000_000, dtype=np.int32)
    joined = train.arrange(ids.reshape(500, 2000)).ravel()
    monkeypatch.setattr(check, "FRAMES", hashlib.sha256(joined).hexdigest())
    clips = check.windows(ids)
    for t in check.REPLAY:
        np.testing.assert_array_equal(clips[t], joined[t-32:t])
    assert clips[100001][-2:].tolist() == [297999, 0]
    assert clips[200001][-2:].tolist() == [295999, 4000]
    assert clips[300001][-2:].tolist() == [299999, 302000]
    # Alter a frame outside all sampled windows in a clip used only after the return.
    ids[302123] = -1
    with pytest.raises(ValueError, match="sequence"):
        check.windows(ids)


class Codec:
    cfg = {"size": 64}

    @staticmethod
    def codes(x):
        return x[:, :, 0, 0].reshape(1, -1, 4, 1, 1).float()/255

    @staticmethod
    def paint(z):
        return z.flatten(1, 2).expand(-1, -1, 64, 64).contiguous()


class Predictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.zeros(2, 4, 1, 1))
        self.bias = torch.nn.Parameter(torch.zeros_like(self.scale))

    def ahead_block(self, z):
        return z[:, -2:]*self.scale+self.bias


def save_fixture(folder, initial, frames, budget, rate, rule):
    for part in ("weights", "clocks", "masks", "optimizer"):
        (folder/part).mkdir(parents=True)
    info = dict(arm=folder.name, seed=41801, model=Codec.cfg, width=16, k=budget, lr=rate,
                initial=check.R.INITIAL[0], base_sha256=check.prior.shared_vision.SHA256,
                frames_sha256=check.FRAMES, million=check.R.MILLION, steps=list(check.SAVES))
    (folder/"info.json").write_text(json.dumps(info))
    learner = train.base.S.Trainer(Codec(), Predictor(), initial.clone(), rule, lr=rate, k=budget)
    log = []
    with torch.random.fork_rng(devices=[]), patch.object(torch.cuda, "get_rng_state", torch.get_rng_state):
        torch.set_rng_state(torch.Generator().manual_seed(41801).get_state())
        for t in (0, *range(31, len(frames)+1)):
            if t > 31:
                learner.batch.copy_(torch.from_numpy(frames[t-32:t])[None])
                log.append(learner.update().numpy())
            if t in check.SAVES or t in check.AUDIT:
                train.base.snapshot(folder, t, learner.opt, budget, saves=check.SAVES,
                                    audit=check.AUDIT)
    rows = np.stack(log)
    np.savez(folder/"trace.npz", losses=rows[:, :2], counts=rows[:, 2].astype(np.int32),
             overlap=rows[:, 3].astype(np.int32), chosen_min=rows[:, 4], skipped_max=rows[:, 5])


@pytest.fixture
def short_lives(tmp_path, monkeypatch):
    for module in (check.R, check.prior):
        monkeypatch.setattr(module, "WIDTH", 16)
        monkeypatch.setattr(module, "K", 2)
    monkeypatch.setattr(writebudget_check, "K", 6)
    monkeypatch.setattr(check, "BUDGET", dict(Ordinary=16, Slow=16, Random=2, Thirty=6))
    monkeypatch.setattr(check, "END", 48)
    monkeypatch.setattr(check, "SAVES", (0, 34, 35, 38, 42, 45, 48))
    monkeypatch.setattr(check, "AUDIT", (31, 32, 35, 36, 38, 39, 42, 43, 47, 48))
    monkeypatch.setattr(check, "REPLAY", (32, 36, 39, 43, 48))
    initial = torch.linspace(-.1, .1, 16)
    monkeypatch.setattr(check.R, "INITIAL", (hashlib.sha256(initial.numpy()).hexdigest(),))
    frames = np.random.default_rng(421).integers(256, size=(48, 64, 64), dtype=np.uint8)
    clips = {t: frames[t-32:t] for t in check.REPLAY}
    for arm in train.ARMS:
        save_fixture(tmp_path/arm, initial, frames, check.BUDGET[arm], train.RATES[arm],
                     "Dense" if arm in ("Ordinary", "Slow") else "Random")
    return clips


def test_four_lives_with_five_steps_each(tmp_path, short_lives):
    for arm in train.ARMS:
        result = check.audit(tmp_path/arm, short_lives, Codec(), Predictor())
        assert result == (11 if arm in ("Random", "Thirty") else 0, [0, 0, 0])


def test_shifted_window_and_wrong_learning_rate(tmp_path, short_lives, monkeypatch):
    wrong = dict(short_lives)
    wrong[43] = short_lives[43][::-1].copy()
    with pytest.raises(ValueError, match="loss at 43"):
        check.audit(tmp_path/"Slow", wrong, Codec(), Predictor())
    path = tmp_path/"Slow/info.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), lr=3.e-5)))
    monkeypatch.setitem(check.RATES, "Slow", 3.e-5)
    with pytest.raises(ValueError, match="Adam weights"):
        check.audit(tmp_path/"Slow", short_lives, Codec(), Predictor())


def test_reconstruct_control_mask_outside_replay(tmp_path, short_lives):
    folder = tmp_path/"Random"
    mask = np.unpackbits(np.load(folder/"masks/45.npy")).astype(bool)
    chosen, unchosen = np.flatnonzero(mask)[0], np.flatnonzero(~mask)[0]
    mask[chosen], mask[unchosen] = False, True
    packed = np.packbits(mask)
    np.save(folder/"masks/45.npy", packed)
    meta = folder/"state_45.json"
    meta.write_text(json.dumps(dict(json.loads(meta.read_text()),
                                    mask=hashlib.sha256(packed).hexdigest())))
    with pytest.raises(ValueError, match="Different random draw"):
        check.audit(tmp_path/"Thirty", short_lives, Codec(), Predictor())


def test_switch_rng_is_checked_against_seed(tmp_path, short_lives):
    path = tmp_path/"Random/optimizer/39.npz"
    with np.load(path) as data:
        row = dict(data)
    row["rng"][0] ^= 1
    np.savez(path, **row)
    with pytest.raises(ValueError, match="Random RNG at 39"):
        check.audit(tmp_path/"Thirty", short_lives, Codec(), Predictor())
