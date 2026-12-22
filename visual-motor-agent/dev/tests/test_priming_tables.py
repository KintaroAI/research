"""CPU-only publication tests with a distinct small fixture per reading."""
import json

import numpy as np
import pytest

import priming_tables as T


def _names():
    yield from ("Original", "Plain", "Clock", "Trace", "Routed", "Primed", "Random")
    yield from ("erase", "sham", "swap0", "swap1", "swap2", "swap3", "swap4")
    for mode in ("Uniform", "UniformMasked", "Gated", "GatedMasked"):
        for t in (0, 500, 3000, 6000, 12000, 24000):
            for suffix in ("", "_restored"):
                yield f"{mode}_{t}{suffix}"


def _save(folder, name, tag):
    value = np.array([tag], np.uint8)
    np.savez(folder/f"{name}.npz", A=value, D=value, Discs=value,
             O=np.array([tag, 252, tag+1, 253], np.uint8))


def _score(pages):
    tag = int(pages["A"][0])
    assert pages["D"][0] == pages["Discs"][0] == tag
    np.testing.assert_array_equal(pages["O"], [tag, 252, tag+1, 253])
    counts = {k: dict(hits=h, n=n) for k, (h, n) in T.ORIGINAL.items()}
    counts["order"] = dict(hits=tag, n=4096)
    return {k: 100*v["hits"]/v["n"] for k, v in counts.items()} | dict(counts=counts)


def _control(pages):
    np.testing.assert_array_equal(pages, [pages[0], pages[0], pages[0]+1, pages[0]+1])
    return 0.


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(T.S, "score", _score)
    monkeypatch.setattr(T.S, "order_score", _control)
    folder = tmp_path/"pages"
    folder.mkdir()
    tags = {name: i for i, name in enumerate(_names())}
    for name, tag in tags.items():
        _save(folder, name, tag)
    return tmp_path, tags


def test_all_readings_and_recount(fixture, capsys):
    out, tags = fixture
    result = T.tables(out)
    assert len(tags) == 62
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines[:-1]] == list(tags)
    assert set(result) == {"calibration", "retention", "restored", "interventions"}
    recovered = {}
    for section in ("calibration", "interventions"):
        for key, row in result[section].items():
            recovered[key] = row["counts"]["order"]["hits"]
    for section, suffix in (("retention", ""), ("restored", "_restored")):
        for policy, rows in result[section].items():
            assert list(rows) == ["0", "500", "3000", "6000", "12000", "24000"]
            for tick, row in rows.items():
                recovered[f"{policy}_{tick}{suffix}"] = row["counts"]["order"]["hits"]
    assert recovered == tags
    path = out/"summary.json"
    original = path.read_bytes()
    assert json.loads(original) == result == T.tables(out)
    _save(out/"pages", "Gated_24000_restored", 89)
    with pytest.raises(ValueError, match="Different archived"):
        T.tables(out)
    assert path.read_bytes() == original


@pytest.mark.parametrize("key", ["A", "D", "joint", "age0", "age0_8", "other", "Discs"])
def test_wrong_baseline_stops_publication(fixture, monkeypatch, key):
    def different(pages):
        row = _score(pages)
        row["counts"][key]["hits"] += 1
        return row

    out, _ = fixture
    monkeypatch.setattr(T.S, "score", different)
    with pytest.raises(ValueError, match=f"Original {key}"):
        T.tables(out)
    assert not (out/"summary.json").exists()


def test_joint_credit_on_repeated_order_prediction_fails(fixture, monkeypatch):
    out, _ = fixture
    monkeypatch.setattr(T.S, "order_score", lambda x: float(x[0] == 7))
    with pytest.raises(ValueError, match="Identical order predictions"):
        T.tables(out)
    assert not (out/"summary.json").exists()
