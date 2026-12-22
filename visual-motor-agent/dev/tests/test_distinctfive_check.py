"""CPU checks for the five independent opening states in task 00386."""
import hashlib
import json

import numpy as np
import pytest
import torch

import distinctfive as T
import distinctfive_check as D


def test_ordered_sources_and_clocks():
    assert tuple(T.DIGESTS.items()) == D.SOURCES and tuple(T.CLOCKS) == D.PRIOR
    assert D.C.schedule(D.C.VISITS)[1:] == (T.SAVES, T.PLAN)
    assert [t for t, _ in D.SOURCES] == [960000, 959500, 720000, 963000, 972000]
    assert len({digest for _, digest in D.SOURCES}) == 5
    assert D.PRIOR == (900480, 900011, 675360, 903294, 911736)


def test_union_includes_entire_last_a_visit():
    D.check_overlap(D.C.schedule(D.C.VISITS)[2])
    D.check_overlap([("A", 1944), ("Discs", 960)])
    for i in (1918, 1920, 1926, 1943):
        with pytest.raises(ValueError, match="Overlapping board"):
            D.check_overlap([("A", i)])
    with pytest.raises(ValueError, match="Repeated motion"):
        D.check_overlap([("Discs", 959)])


def test_audit_rejects_bad_sources(tmp_path, monkeypatch):
    run = tmp_path/"Run"
    run.mkdir()
    sources, states = [], {}
    for i, (tick, _) in enumerate(D.SOURCES):
        content = bytes([i])
        (run/f"{tick}.pt").write_bytes(content)
        sources.append((tick, hashlib.sha256(content).hexdigest()))
        states[tick] = dict(updates=D.PRIOR[i], weights=torch.ones(3)*i, moments=torch.ones(2, 3))
    monkeypatch.setattr(D, "SOURCES", sources)
    monkeypatch.setattr(D.C.A, "checkpoint", lambda path, tick, mode: states[tick])
    rows, metadata = D.parents(tmp_path)
    assert rows.shape == (5, 32) and [x["tick"] for x in metadata] == list(states)
    states[959500]["updates"] += 1
    with pytest.raises(ValueError, match="parent clock"):
        D.parents(tmp_path)
    states[959500]["updates"] -= 1
    states[972000]["weights"] = states[960000]["weights"]
    with pytest.raises(ValueError, match="Duplicate parent weights"):
        D.parents(tmp_path)
    (run/"963000.pt").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Wrong vm-00241"):
        D.parents(tmp_path)


def test_only_winner_clock_advances_and_replay_uses_its_initial_clock(tmp_path, monkeypatch):
    monkeypatch.setattr(D.C, "WIDTH", 3)
    for name in ("weights", "moments"):
        (tmp_path/name).mkdir()

    def save(name, row):
        token = hashlib.sha256(row).hexdigest()
        np.save(tmp_path/name/f"{token}.npy", row)
        return token

    writer = 3
    values = np.arange(15, dtype=np.float32).reshape(5, 3)
    moments = np.arange(30, dtype=np.float32).reshape(5, 2, 3)
    opening = dict(weights=[save("weights", w) for w in values],
                   moments=[save("moments", m) for m in moments], steps=list(D.PRIOR))
    (tmp_path/"state_0.json").write_text(json.dumps(opening))
    base = np.stack([D.C.digest(w, m) for w, m in zip(values, moments, strict=True)])
    after = values.copy()
    after[writer] += 1.
    updated = dict(weights=[save("weights", w) for w in after], moments=None, steps=list(D.PRIOR))
    updated["steps"][writer] += 469
    (tmp_path/"state_500.json").write_text(json.dumps(updated))
    costs = np.zeros((1, 5, 2), np.float32)
    log = np.array([writer], np.uint8), costs, [None], base[None]

    def replay(codec, net, x, w, m, clock, reference):
        assert clock == D.PRIOR[writer]
        np.testing.assert_array_equal(w, values[writer], strict=True)
        np.testing.assert_array_equal(m, moments[writer], strict=True)
        return w + 1.

    monkeypatch.setattr(D.C.A, "replay", replay)
    monkeypatch.setattr(D.C.A, "evidence", lambda *args: costs[0])
    args = tmp_path, log, (0, 500), (0,), {0:None}, None, None
    tokens, count = D.states(*args, base, True)
    assert count == 469 and tokens[500] == updated["weights"]
    with pytest.raises(AssertionError):
        D.states(*args, base[::-1], True)
    updated["steps"][0] += 469
    (tmp_path/"state_500.json").write_text(json.dumps(updated))
    with pytest.raises(AssertionError):
        D.states(*args, base, True)
    opening["moments"].reverse()
    (tmp_path/"state_0.json").write_text(json.dumps(opening))
    with pytest.raises(AssertionError):
        D.checkpoint(tmp_path, 0, True, log[0], base[None])
