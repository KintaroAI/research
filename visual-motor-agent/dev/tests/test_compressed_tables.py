"""Task 00209. Inclusive limits, payload sizes and joining archived choices."""
from itertools import product
import json

import numpy as np
import pytest

pytest.importorskip("torch")
import compressed_tables as T
from test_gate_check import raw, starts


def test_exact_threshold_and_one_failed_record():
    n = np.full((4, 2), 200)
    full = np.full((4, 2), 0.8)
    candidate = np.ones((4, 2))
    assert T.shortfall(full, candidate, n) == (0., True)
    candidate[-1, 1] = 154/200  # 0.8 - 0.77 rounds slightly above 0.03.
    assert T.shortfall(full, candidate, n) == (3., True)
    candidate[-1, 1] = 153/200
    assert T.shortfall(full, candidate, n) == (3.5, False)
    candidate[0, 0] = .999
    with pytest.raises(AssertionError):
        T.shortfall(full, candidate, n)
    with pytest.raises(ValueError):
        T.shortfall(full, candidate, n*0)


def test_lightest_payload_must_pass_every_world_and_order():
    data = dict(sizes=[256, 128, 36, 36, 68, 68])
    for first, fmt, d in product(T.C.ORDERS, T.FORMATS, T.E.DOMAINS):
        prefix = f"{first}_{fmt}_{d}_Gate_"
        data[prefix + "n"] = np.full((4, 2, 5), 200)
        held = np.zeros((4, 2, 5)) if fmt != "Full" else np.ones((4, 2, 5))
        held[..., 1] = .8 if fmt == "Full" else .77
        data[prefix + T.E.KINDS[d][0]] = held
    assert T.decisions(data)["smallest"] == ["Old4", "Diff4"]
    data["Court_Old4_court_Gate_ball"][3, 1, 1] = .755
    result = T.decisions(data)
    assert result["smallest"] == ["Diff4"]
    assert result["Court"]["Old4"] == {"court_pp": 4.5, "discs_pp": 3., "worst_pp": 4.5, "pass": False}
    data["Discs_Diff4_discs_Gate_food"][0, 0, 1] = .765
    assert T.decisions(data)["smallest"] == ["Old8", "Diff8"]
    for fmt in ("Half", "Old8", "Diff8"):
        data[f"Discs_{fmt}_court_Gate_ball"][1, 0, 1] = 0.
    assert T.decisions(data)["smallest"] == []
    data["Discs_Diff4_discs_Gate_n"][0, 0, 1] -= 1
    with pytest.raises(AssertionError):
        T.decisions(data)


def packed(previous, out):
    (out / "packed").mkdir(parents=True)
    params = dict(eye=32, predictor=31, hand=3)
    for first, seed in product(T.C.ORDERS, (1, 2)):
        run = previous / f"{first}_Ordinary_s{seed}"
        run.mkdir(parents=True)
        (run / "info.json").write_text(json.dumps(dict(params=params)))
        values = np.arange(sum(params.values()), dtype=np.float32)
        for fmt in T.P.FORMATS:
            T.P.payload(out, first, fmt, seed).write_bytes(T.P.encode(values, values, fmt))


def test_count_scales_padding_and_all_four_payloads(tmp_path):
    previous, out = tmp_path / "previous", tmp_path / "out"
    packed(previous, out)
    np.testing.assert_array_equal(T.sizes(out, previous), [264, 132, 72, 72, 136, 136])
    path = T.P.payload(out, "Discs", "Old8", 2)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="136 payload bytes"):
        T.sizes(out, previous)


def test_saved_choices_and_previous_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(T.C, "ORDERS", ("Court",))
    monkeypatch.setattr(T.E, "DOMAINS", ("court",))
    monkeypatch.setattr(T.E, "EXAMS", {"work": 1001})
    previous, gates, out = (tmp_path / name for name in ("old", "gates", "out"))
    marks = {"court": {"work": "hash"}}
    packed(previous, out)
    prior = dict(ticks=T.E.TICKS, steps=T.C.STEPS, switch=T.C.SWITCH)

    def record(fmt, seed):
        return next(T.P.records(out, previous, gates, "Court", fmt, seed, "court", marks))

    def forecast(pair, hits):
        path, meta = pair
        a = raw("court", hits)
        row = T.E.measure(a, "court")
        T.E.save(path, a, dict(meta, held={k: row[k] for k in T.E.KINDS["court"]}))
        return row

    # Full chooses Frozen throughout. Packed candidates tie with Ordinary from
    # start 100 on, including the 56 starts with no active ball.
    sq = np.ones(256, dtype=np.int64)
    original = dict(starts(), slow_sq=sq-1, combined_sq=sq, fast=np.zeros(256, bool))
    fast = np.arange(256) >= 100
    new = dict(original, slow_sq=fast.astype(np.int64), fast=fast)
    for seed in (1, 2):
        _, _, (path, meta), frozen, ordinary = record("Full", seed)
        T.E.save(path, original, meta)
        old = forecast(frozen, slice(100))
        live = forecast(ordinary, slice(100, 200))
        for name, row in dict(Frozen=old, Ordinary=live, Gate=dict(old, fast=0.)).items():
            for field, value in row.items():
                prior[f"Court_court_{name}_{field}"] = np.broadcast_to(value, (1, 2, 5, *np.shape(value)))
        for fmt in T.P.FORMATS:
            (path, meta), prediction, *_ = record(fmt, seed)
            T.E.save(path, new, meta)
            forecast(prediction, slice(90))
    np.savez(gates / "worlds.npz", **prior)
    data = T.collect(out, previous, gates, marks)
    np.testing.assert_array_equal(data["Court_Full_court_Gate_ball"][..., 1], .5)
    np.testing.assert_array_equal(data["Court_Old4_court_Raw_ball"][..., 1], .45)
    np.testing.assert_array_equal(data["Court_Old4_court_Gate_ball"][..., 1], .95)
    np.testing.assert_array_equal(data["Court_Old4_court_Gate_n"], 200)
    np.testing.assert_array_equal(data["Court_Old4_court_fast"], 156/256)
    # A fresh digest and unchanged masks cannot hide changed Ordinary errors.
    (path, meta), *_ = record("Old4", 2)
    T.E.save(path, dict(new, slow_sq=new["slow_sq"]+1, combined_sq=sq+1), meta)
    with pytest.raises(AssertionError, match="Ordinary errors differ"):
        T.collect(out, previous, gates, marks)
    T.E.save(path, new, meta)
    prior["Court_court_Gate_fast"] = np.ones((1, 2, 5))
    np.savez(gates / "worlds.npz", **prior)
    with pytest.raises(AssertionError, match="Court_court_Gate_fast"):
        T.collect(out, previous, gates, marks)
