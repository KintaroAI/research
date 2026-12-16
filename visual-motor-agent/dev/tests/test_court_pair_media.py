"""Check the independent sources, four example pairs and synchronized forecast clock."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
import court_pair_media as M


def test_registered_sources_and_summary_override(tmp_path, monkeypatch):
    def runs(root, env):
        models = {}
        for seed in (1, 2):
            folder = root / f"Eight_s{seed}"
            folder.mkdir(parents=True)
            model = dict(block=8, window=32, clip=4, tokens=16, joint=1)
            cfg = dict(env=env, model=model, online=dict(steps=60000))
            (folder / "info.json").write_text(json.dumps(dict(seed=seed, config=cfg)))
            models["Eight", seed] = folder, "latent_wm", 1
        return models

    court, discs = tmp_path / "court", tmp_path / "discs"
    top = runs(court, M.C.ENV)
    bottom = runs(discs, dict(kind="watch"))
    monkeypatch.setattr(M.D, "exam_for", lambda env, name: env["kind"] if name == "spare3001" else None)
    monkeypatch.setattr(M.D, "fingerprint", lambda exam: exam + "-mark")
    monkeypatch.setattr(M.D, "collect", lambda roots, steps: (None, None, bottom, "watch-mark"))

    def read(summary, roots, steps, mark):
        assert roots == {"Eight": court} and steps == [60000] and mark == "breakout-mark"
        assert summary["which"] == "interim"
        return None, None, top

    monkeypatch.setattr(M.C, "collect", read)
    interim = tmp_path / "other.npz"
    np.savez(interim, which="interim")
    assert M.source(court, "breakout", interim) == ("breakout", top)
    interim.rename(court / "court.npz")
    assert M.source(court, "breakout") == ("breakout", top)
    assert M.source(discs, "watch") == ("watch", bottom)
    with pytest.raises(ValueError, match="Expected the 60k"):
        M.source(court, "watch")
    top["Eight", 2] = (court / "Other_s2", "latent_wm", 1)
    with pytest.raises(ValueError, match="Wrong source"):
        M.source(court, "breakout")
    monkeypatch.setattr(M.D, "collect", lambda *_: (None, None, bottom, "wrong"))
    with pytest.raises(ValueError, match="recording"):
        M.source(discs, "watch")


def test_two_rows_keep_their_own_starts_and_seeds(monkeypatch):
    def scenes(exam):
        if exam.kind == "breakout":
            return [0, 0, 1, 9], [200, 700, 200, 1450], ["flight", "hit", "flight", "miss"]
        return [0, 0, 1, 1], [200, 1075, 200, 325], ["flight", "turn"] * 2

    def predict(base, step, exam, e, s):
        assert step == 60000
        return {("Eight", j): np.broadcast_to((np.arange(4, dtype=np.uint8) + base + 10*j)[:, None, None, None],
                                               (4, 100, 64, 64)) for j in (1, 2)}

    def frames(exam, e, s, columns, real, scale, title, hold):
        assert real == 24 and scale == 5 and hold == 10
        assert M.V.font(13).getlength(title) < 960
        assert all(M.V.font(12).getlength(name + " (watching)") < 320 for name, _ in columns)
        assert [p.shape for _, p in columns] == [(1, 100, 64, 64)] * 2
        yield np.array([[e[0], s[0], *(p[0, 0, 0, 0] for _, p in columns)]])

    monkeypatch.setattr(M.C, "scenes", scenes)
    monkeypatch.setattr(M.D, "predictions", predict)
    monkeypatch.setattr(M.V, "frames", frames)
    top = M.strip(SimpleNamespace(kind="breakout", seed=3001, S=64), 0)
    bottom = M.strip(SimpleNamespace(kind="watch", seed=3001, S=64), 100)
    pairs = list(M.paired_frames(top, bottom))
    assert len(pairs) == 4
    np.testing.assert_array_equal(pairs[1], [[0, 700, 11, 21], [0, 1075, 111, 121]])
    np.testing.assert_array_equal(pairs[-1], [[9, 1450, 13, 23], [1, 325, 113, 123]])
    with pytest.raises(ValueError):
        list(M.paired_frames(pairs, pairs[:-1]))
    with pytest.raises(ValueError, match="dimensions"):
        list(M.paired_frames(pairs, [p[:1] for p in pairs]))
