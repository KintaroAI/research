"""Task 00433. Small CPU continuations and corrupted resume, clip and trace fixtures."""
import json

import numpy as np
import pytest
import torch

import cursormillion_verify as check
import cursor_world
from salience import Trainer


def manifest(root):
    files = {p.relative_to(root).as_posix(): check.digest(p.read_bytes())
             for p in root.rglob("*") if p.is_file() and p.name != "SHA256RESULT"}
    path = root/"SHA256RESULT"
    path.write_text("".join(f"{value}  {name}\n" for name, value in files.items()))
    return check.digest(path.read_bytes())


def test_episode_generator_and_absolute_ticks():
    rows = check.demonstrations(500)
    np.testing.assert_array_equal(rows, cursor_world.demonstrations(500, 42202))
    assert check.REPLAY == (100001, 125001, 1100000)
    assert check.START == check.TICKS[0] == 100000
    assert check.END == check.TICKS[-1] == 1100000
    assert all(t in check.AUDIT and t-1 in (*check.AUDIT, check.START) for t in check.REPLAY)


class Codec:
    @staticmethod
    def codes(frames):
        return (frames[:, :, 4:8, 38:42].float()/255).reshape(len(frames), -1, 4, 4, 4).repeat(
            1, 1, 16, 1, 1)

    @staticmethod
    def paint(z):
        return z[:, :, :4].flatten(1, 2).repeat(1, 1, 16, 16)


def save(path, t, model, opt):
    w = opt.weights.numpy()
    if model:
        np.save(path/f"weights/{t}.npy", w)
        (path/f"state_{t}.json").write_text(json.dumps(dict(tick=t, sha256=check.digest(w))))
    np.savez(path/f"audit/{t}.npz", weights=w, m=opt.m.numpy(), v=opt.v.numpy())


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    for name, value in dict(TICKS=(4, 8, 10, 12), AUDIT=(5, 8, 9, 10, 11, 12),
                            REPLAY=(5, 9, 12), START=4, END=12, CHUNK=4).items():
        monkeypatch.setattr(check, name, value)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "cpu")
    parent, widths, folder = tmp_path/"411", tmp_path/"417", tmp_path/"418/W4"
    (parent/"Ordinary").mkdir(parents=True)
    rows = cursor_world.demonstrations(12, 42202)
    np.savez(parent/"demos.npz", teach=rows[:4])
    commands = check.V.build(rows)
    boards = check.squares.boards()
    lights = check.squares.lights(len(rows))
    (parent/"Ordinary/info.json").write_text(json.dumps(dict(first=check.digest(commands[:4]),
            book=check.digest(boards), light_seed=42601)))
    monkeypatch.setattr(check, "PARENT", manifest(parent))
    prefix, hashes, clips = check.inputs(parent)
    assert check.digest(lights[:4]) == prefix["lights"]
    assert check.digest(rows) == hashes["demos"]
    # The first command of this branch must still see all three preceding commands.
    assert (commands[4, :6:2] >= 1296).all()
    source = widths/"W4"
    for path in (folder, source):
        (path/"weights").mkdir(parents=True)
        (path/"audit").mkdir()
    codec = Codec()
    net, vector = check.fresh(4)
    trainer = Trainer(codec, net, torch.from_numpy(vector.copy()), "Dense", lr=3.e-5, k=len(vector))
    trace = []
    for t in range(1, 13):
        raw = check.squares.render(t-1, commands, boards, lights)
        trainer.batch.copy_(torch.from_numpy(raw[None]))
        trace.append(trainer.update().numpy())
        if t == 4:
            save(source, t, True, trainer.opt)
        if t in check.AUDIT:
            save(folder, t, t in check.TICKS, trainer.opt)
    for name in ("weights/4.npy", "state_4.json"):
        (folder/name).write_bytes((source/name).read_bytes())
    np.save(folder/"trace.npy", np.stack(trace[4:]))
    common = dict(arm="W4", width=4, parameters=2152, device="cpu", seed=43201, lr=3.e-5,
                  parent=check.PARENT, vision=check.V.shared_vision.SHA256)
    (source/"info.json").write_text(json.dumps(dict(number=417, **common, **prefix)))
    monkeypatch.setattr(check, "SOURCE", manifest(widths))
    (folder/"info.json").write_text(json.dumps(dict(number=418, **common, **hashes,
            widths=check.SOURCE, start=4, chunk=4, ticks=check.TICKS)))
    return folder, widths, check.R.manifest(widths, check.SOURCE), 4, "cpu", codec, prefix, hashes, clips


def test_continued_and_lost_history(tiny):
    check.audit(*tiny)
    tiny[-1][5][:24] = 0
    with pytest.raises(ValueError, match="losses"):
        check.audit(*tiny)


@pytest.mark.parametrize("t,field", [(4, "m"), (5, "v"), (8, "m"), (10, "weights"), (12, "m")])
def test_damaged_optimizer(tiny, t, field):
    file = (tiny[1]/"W4" if t == 4 else tiny[0])/f"audit/{t}.npz"
    with np.load(file) as snapshot:
        values = dict(snapshot)
    values[field][-1] += .01
    np.savez(file, **values)
    with pytest.raises(ValueError, match="manifest|Adam"):
        check.audit(*tiny)


def test_bad_prefix_and_mask(tiny):
    with pytest.raises(ValueError, match="prefix"):
        check.audit(*tiny[:6], dict(tiny[6], ids="wrong"), *tiny[7:])
    path = tiny[0]/"trace.npy"
    trace = np.load(path)
    trace[0, 3] = 0
    np.save(path, trace)
    with pytest.raises(ValueError, match="dense"):
        check.audit(*tiny)
