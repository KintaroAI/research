"""Check a nonfinal step, isolated output and independent recount."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
import rollout_probe as P


def test_probe_records_only_requested_arm_then_recounts(tmp_path, monkeypatch):
    args = SimpleNamespace(id=183, data=tmp_path, out=tmp_path / "exp_00183",
                           world="discs", arm="Feed", seed=2, step=25000, check=False)
    root = args.out / "discs"
    run = root / "Feed_s2"
    run.mkdir(parents=True)
    cfg = P.S.R.settings("Feed")[-1]
    info = dict(seed=2, config=dict(model=cfg, env={}, online=dict(steps=60000)))
    (run / "info.json").write_text(json.dumps(info))
    dest = args.out / "probe/discs/Feed_s2_25000"
    calls = []

    def load(path, step, module, passes, device):
        assert (path, step, module, passes, device) == (run, 25000, "consistency_wm", 1, "cpu")
        calls.append("open")
        return SimpleNamespace(model=SimpleNamespace(cfg=cfg), close=lambda: calls.append("close"))

    def record(replay, world, source, arm, seed, name, exam, adapter):
        assert (world, source, arm, seed) == ("discs", root, "Feed", 2)
        assert replay.out == dest and replay.step == 25000 and name == exam
        assert (adapter is None) == replay.check
        calls.append(name)
        if not replay.check:
            dest.mkdir(exist_ok=True, parents=True)
        frames = np.zeros((2, 4, 4), np.uint8)
        scores = P.S.inspect(frames, frames, np.array([1, 0]), 21, 94)
        return [dict(world=world, arm=arm, seed=seed, exam=name, tick=t, hit=0, other_hit=0, **scores)
                for t in P.S.TICKS]

    monkeypatch.setattr(P.S.F, "load_adapter", load)
    monkeypatch.setattr(P.S.E, "exam_for", lambda env, name: name)
    monkeypatch.setattr(P.S, "record", record)
    P.main(args)
    assert not (args.out / "sanity").exists()
    assert len(json.loads((dest / "results.json").read_text())["rows"]) == 8
    args.check = True
    P.main(args)
    assert calls == ["open", *P.S.E.EXAMS, "close", *P.S.E.EXAMS]
    (dest / "summary.md").write_text("damaged")
    with pytest.raises(AssertionError):
        P.main(args)
    args.arm = "Quad"
    with pytest.raises(ValueError, match="vm-00183"):
        P.main(args)
