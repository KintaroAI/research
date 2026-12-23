"""Task 00406. Fixed open probes, routing evidence and pairs at each save."""
import hashlib
import json

import numpy as np
import pytest

import cross_data
import tencontest_eval as E


def test_open_horizons_and_copy():
    truth = E.targets("right")[1]["correct"]
    a = cross_data.exam("A")
    correct = E.measure(dict(A=cross_data.render(a["future"][:, :, 6].reshape(896, 16)),
                             Discs=E.cross_discs.cases()[1][:, 7],
                             Breakout=E.court.cases()[1][:, 7]), truth)
    assert correct["pct"] == {k: 100 for k in E.TOTALS}
    copied = E.measure(dict(A=E.base.visible("A")[:, -1], Discs=E.base.visible("Discs")[:, -1],
                            Breakout=E.court.visible()[:, -1]), truth)
    assert copied["counts"] == dict(A=dict(n=14336, hits=0),
                                    food=dict(n=2048, hits=22, misses=0),
                                    poison=dict(n=2048, hits=45, misses=0),
                                    ball=dict(n=1005, hits=6, misses=843),
                                    paddle=dict(n=1024, hits=273, misses=14))


def test_pair_rounding_does_not_wrap():
    x = np.array([0, 1, 255, 254, 200, 129], np.uint8)
    y = np.array([1, 2, 255, 255, 202, 128], np.uint8)
    np.testing.assert_array_equal(E.pair_image(x, y),
                                  np.array([0, 2, 255, 254, 201, 128], np.uint8), strict=True)


def test_observed_pixel_mse_ignores_latent_and_resolves_ties(monkeypatch):
    monkeypatch.setattr(E, "ROWS", dict(A=3, Discs=3, Breakout=3))

    def candidate(codec, net, model, cases):
        data = {}
        for w, offset in cases.items():
            # Latent error favors 0, pixel error favors 9 on one history, and all tie last.
            mse = [int(model != offset), int(model != 9), 0]
            data[w+"_loss"] = np.column_stack(([model]*3, mse)).astype(np.float32)
            data[w+"_pixels"] = np.full((3, 1), model+offset, np.uint8)
        return data

    monkeypatch.setattr(E.base, "candidate", candidate)
    monkeypatch.setattr(E, "measure", lambda x, _: {k: v[:, 0].tolist() for k, v in x.items()})
    images = [E.forecast(None, None, i, {"A": 1, "Discs": 2}, 3) for i in range(10)]
    row = E.auto(images, None)
    assert row["A"] == [2, 10, 1] and row["Discs"] == [4, 11, 2] and row["Breakout"] == [6, 12, 3]
    assert row["choice"]["Breakout"] == [1, 0, 0, 1, 0, 0, 0, 0, 0, 1]
    images[0]["A_loss"][0] = np.nan
    with pytest.raises(ValueError):
        E.auto(images, None)


def test_follow_cache_and_reading_after_pair_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "WIDTH", 1)
    monkeypatch.setattr(E, "ROWS", {"A": 1})
    monkeypatch.setattr(E, "TOTALS", {"A": 10})
    names, calls = [], []
    (tmp_path/"weights").mkdir()
    for i in range(11):
        vec = np.array([i], np.float32)
        key = hashlib.sha256(vec).hexdigest()
        np.save(tmp_path/"weights"/f"{key}.npy", vec)
        names.append(key)

    def publish(tick, active, weights):
        path = tmp_path/f"state_{tick}.json"
        path.write_text(json.dumps(dict(weights=weights, active=active)))

    def forecast(vec):
        calls.append(int(vec[0]))
        return dict(A_pixels=vec.astype(np.uint8), A_loss=vec)

    def measure(data, truth):
        hits = int(data["A"][0])
        return dict(counts=dict(A=dict(hits=hits, n=10)), pct=dict(A=hits*10))

    publish(0, [], names[:10])
    monkeypatch.setattr(E.time, "sleep", lambda _: publish(6000, [1, 0], [names[10], *names[1:10]]))
    monkeypatch.setattr(E, "measure", measure)
    E.run(tmp_path, (0, 6000), forecast, None, {"copy": True}, 1, True)
    assert calls == list(range(11))
    assert len(list((tmp_path/"forecasts").glob("*.npz"))) == 11
    t0, t1 = [json.loads((tmp_path/f"test_{t}.json").read_text()) for t in (0, 6000)]
    assert t0["Pair"] is None and t0["active"] == [] and t0["Best"] == {"A": 9}
    assert t1["Copy"] == {"copy": True} and t1["Best"] == {"A": 0}
    assert t1["active"] == [1, 0] and t1["Pair"]["pct"]["A"] == 60
    assert t1["forced"][0]["pct"]["A"] == 100 and t1["Auto"]["pct"]["A"] == 10
    publish(6000, [1, 1], names[:10])
    with pytest.raises(ValueError):
        E.state(tmp_path, 6000, False)
    np.save(tmp_path/"weights"/f"{names[0]}.npy", np.ones(1, np.float32))
    with pytest.raises(ValueError):
        E.weights(tmp_path, names[0])
