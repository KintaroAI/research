"""Task 00434. CPU fixtures for open-loop reconstruction and optimizer replay."""
import json

import numpy as np
import pytest
import torch

import deepgrowth_verify
from salience import Trainer
import selfplay_verify as check
import square_world


def test_unrounded_decision_and_tie():
    patches = np.full((2, 4, 5, 8, 8), .5, np.float32)
    patches[0, 0, 3, 0, 0] = np.nextafter(np.float32(.5), np.float32(1))
    assert np.unique((patches*255).round()).size == 1
    assert check.decode(patches).tolist() == [b"R", b"?"]
    patches[1, 3, 2, 4, 6] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        check.decode(patches)


def test_matched_episode_draws_and_timeouts():
    legal = check.C.trials()[1]
    ties = np.full(40, b"?", dtype="S1")
    initial, after, timeout = check.simulate(ties, legal)
    np.testing.assert_array_equal(initial, after)
    assert np.flatnonzero(timeout).tolist() == [0, 12, 24, 36]
    assert initial[timeout].tolist() == [[3, 8], [17, 15], [6, 8], [24, 8]]
    wins = ties.copy()
    wins[:6] = np.frombuffer(b"LDCDDC", dtype="S1")
    old, new, reset = check.simulate(wins, legal)
    assert new[[2, 5]].tolist() == [[8, 20], [20, 8]]
    assert np.flatnonzero(reset).tolist() == [0, 6, 18, 30]
    np.testing.assert_array_equal(initial[timeout], old[reset])
    # First click at the deadline, then a complete second budget.
    late = ties.copy()
    late[9:12] = wins[:3]
    assert np.flatnonzero(check.simulate(late, legal)[2]).tolist() == [0, 24, 36]


@pytest.mark.parametrize("mode", ("Raw", "Lit"))
def test_resets_blank_ties_and_nonwinning_feedback(mode, tmp_path, monkeypatch):
    monkeypatch.setattr(check, "LENGTH", 8)
    monkeypatch.setattr(check, "TICKS", tuple(range(9)))
    actions = np.frombuffer(b"LDCDDC?R", dtype="S1")
    before, after, reset = check.simulate(actions, check.C.trials()[1])
    raw = np.full((8, 4, 5, 8, 8), .101, np.float32)
    for i, ch in enumerate(actions):
        if ch != b"?":
            raw[i, :, check.COMMANDS[:5] == ch] = .713
    path = tmp_path/"stream.npz"
    data = dict(squares=raw, actions=actions, reset=reset, before=before, after=after)
    np.savez(path, **data)
    clips = check.stream(path, mode)
    lit = square_world.lights(8, 43402)
    for t in range(1, 9):
        i = t-1
        clip = clips[t][0]
        board = square_world.draw(*before[i])
        if reset[i]:
            assert (clip[:24] == board).all()
        else:
            np.testing.assert_array_equal(clip[:24], clips[t-1][0][8:])
        if mode == "Lit":
            expected = square_world.signal(*before[i], actions[i].decode(), lit[i])
        else:
            expected = np.tile(board, (4, 1, 1)).astype(np.float32)
            for j, x in enumerate(range(8, 49, 10)):
                expected[:, 4:12, x:x+8] = raw[i, :, j]*255
        np.testing.assert_array_equal(clip[24:28], expected)
        assert (clip[28:] == square_world.draw(*after[i])).all()
    reset[6] = False
    np.savez(path, **data)
    with pytest.raises(ValueError, match="live reset"):
        check.stream(path, mode)


class Codec:
    @staticmethod
    def codes(x):
        return (x[:, :, 4:8, 8:12]/255).reshape(len(x), -1, 4, 4, 4)

    @staticmethod
    def paint(z):
        return (z.flatten(1, 2).repeat(1, 1, 16, 16)+torch.arange(64)/128).sigmoid()


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = torch.nn.Parameter(torch.zeros(2, 4, 4, 4))

    def ahead_block(self, z):
        return self.delta[None]+z.mean(1, keepdim=True)


@pytest.mark.parametrize("mode", ("Raw", "Lit"))
def test_live_updates_and_forecast_integrity(mode, tmp_path, monkeypatch):
    # Four decisions with a tiny real dense learner and saved optimizer state.
    n = 128
    for name, value in dict(TICKS=(0, 1, 2, 4), AUDIT=(1, 2, 3, 4), LENGTH=4, WIDTH=n,
                            REPLAY=(1, 3, 4)).items():
        monkeypatch.setattr(check, name, value)
    monkeypatch.setattr(deepgrowth_verify, "OLD", n)
    net, codec = Model(), Codec()
    trainer = Trainer(codec, net, torch.zeros(n), "Dense", lr=3.e-5, k=n)
    opt = trainer.opt
    opt.steps.fill_(100000)
    opt.mask.fill_(True)
    opt.m.fill_(1.e-5)
    opt.v.fill_(1.e-8)
    initial = {k: getattr(opt, k).numpy().copy() for k in ("weights", "m", "v", "steps", "mask")}
    (tmp_path/"weights").mkdir()
    (tmp_path/"audit").mkdir()
    info = dict(number=419, mode=mode, parent=check.PARENT, vision=check.V.shared_vision.SHA256,
                device="cpu", lr=3.e-5, ticks=check.TICKS, seed=43401, start=100000,
                width=n, length=4)
    (tmp_path/"info.json").write_text(json.dumps(info))
    # All decisions open with click on an unaligned board, leaving its state unchanged.
    board = square_world.draw(3, 8)
    history = np.tile(board, (24, 1, 1)).astype(np.float32)
    signals = square_world.lights(4, 43402)
    raw, rows = [], []
    for t in range(5):
        if t:
            with torch.no_grad():
                z = codec.codes(torch.from_numpy(history[None]))
                paint = codec.paint(net.ahead_block(z)+z[:, -1:])[0, :4].numpy()
            patches = np.stack([paint[:, 4:12, x:x+8] for x in range(8, 49, 10)], axis=1)
            raw.append(patches)
            signal = square_world.signal(3, 8, "C", signals[t-1]).astype(np.float32)
            if mode == "Raw":
                for x in range(8, 49, 10):
                    signal[:, 4:12, x:x+8] = paint[:, 4:12, x:x+8]*255
            clip = np.concatenate((history, signal, np.tile(board, (4, 1, 1))))
            history = clip[8:]
            trainer.batch = torch.from_numpy(clip[None])
            rows.append(trainer.update().numpy())
            np.savez(tmp_path/f"audit/{t}.npz", weights=opt.weights.numpy(),
                     m=opt.m.numpy(), v=opt.v.numpy())
        if t in check.TICKS:
            w = opt.weights.numpy()
            np.save(tmp_path/f"weights/{t}.npy", w)
            (tmp_path/f"state_{t}.json").write_text(json.dumps(dict(tick=t, sha256=check.digest(w))))
    np.save(tmp_path/"trace.npy", np.stack(rows))
    positions = np.tile(np.array([3, 8], np.uint8), (4, 1))
    np.savez(tmp_path/"stream.npz", squares=np.stack(raw), before=positions, after=positions,
             actions=np.full(4, b"C", "S1"), reset=np.array([True, False, False, False]))
    trace = check.records(tmp_path, "cpu", mode)
    clips = check.stream(tmp_path/"stream.npz", mode)
    args = (tmp_path, initial, trace, clips, codec, net)
    check.audit(*args)
    clips[2][1][2, 1, 3, 3] += .001
    with pytest.raises(ValueError, match="raw forecast"):
        check.audit(*args)
    initial["m"].fill(0)
    with pytest.raises(ValueError, match="Adam"):
        check.audit(*args)
