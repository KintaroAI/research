"""Independent packed-byte, checkpoint, and paired-decision tests for task 00209."""
import hashlib
from itertools import product
import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import compressed as P
import compressed_check as V
import compressed_tables as T
from forecast_eval import save
from test_gate_check import raw, starts


def test_residual_sign_ties_scale_table_and_final_padding():
    live = np.full(65, 10, dtype=np.float32)
    old = live.copy()
    old[:6] += [-14, 14, -1, 1, 3, 5]
    payload, decoded = V.encoding(old, live, "Diff4")
    assert payload == bytes.fromhex("00000040 0000803f e0 77 99") + b"\x77" * 61
    np.testing.assert_array_equal(decoded[:6], [-4, 24, 10, 10, 14, 14])
    np.testing.assert_array_equal(decoded[6:], live[6:])
    old[64] = -127
    payload, decoded = V.encoding(old, live, "Old8")
    assert payload[8 + 64:] == b"\x00" + b"\x7f" * 63
    assert decoded[-1] == -127
    assert V.encoding(old, live, "Half")[0] == old.astype("<f2").tobytes()


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    previous, out = tmp_path / "previous", tmp_path / "out"
    (out / "packed").mkdir(parents=True)
    rng = np.random.default_rng(34)
    for first, seed in product(V.C.ORDERS, (1, 2)):
        run = previous / f"{first}_Ordinary_s{seed}"
        run.mkdir(parents=True)
        info = dict(first=first, seed=seed, arm="Ordinary", params={"linear": 65}, config={"model": {}})
        (run / "info.json").write_text(json.dumps(info))
        old, live = rng.standard_normal((2, 65), dtype=np.float32)
        for step, values in ((0, old), (V.STEP, live)):
            state = dict(weight=torch.tensor(values[:-1]).reshape(1, 64), bias=torch.tensor(values[-1:]))
            torch.save(dict(state=state, cfg={}), run / f"ckpt_{step:08d}.pt")
        for fmt in P.FORMATS:
            P.payload(out, first, fmt, seed).write_bytes(P.encode(old, live, fmt))

    def source(root, first, arm, seed, step):
        path = root / f"{first}_{arm}_s{seed}" / f"ckpt_{step:08d}.pt"
        model = torch.nn.Linear(64, 1).eval()
        model.cfg = {}
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
        return SimpleNamespace(model=model, close=lambda: None)

    monkeypatch.setattr(P.C, "adapter", source)
    monkeypatch.setattr(V, "PARAMS", 65)
    return out, previous


def test_rebuild_tiny_checkpoint_and_reject_one_wrong_byte(tiny):
    out, previous = tiny
    hashes = {f: hashlib.sha256(f.read_bytes()).hexdigest() for f in previous.rglob("*") if f.is_file()}
    sizes, sources = V.payloads(out, previous, hashes)
    assert sizes == [260, 130, 72, 72, 136, 136] and len(sources) == 20
    path = P.payload(out, "Court", "Old4", 1)
    payload = bytearray(path.read_bytes())
    payload[-1] ^= 1  # Corruption in padding alone must still fail.
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="packed weights"):
        V.payloads(out, previous, hashes)


def test_full_archive_both_worlds_locked_choices_and_current_errors(tiny, tmp_path):
    out, previous = tiny
    mixed, gates = tmp_path / "mixed", tmp_path / "gates"
    before = dict(ticks=P.E.TICKS, steps=P.C.STEPS, switch=120000)
    prior = before.copy()
    for d, (exam, seed) in product(P.E.DOMAINS, P.E.EXAMS.items()):
        meta = dict(domain=d, life="Mixed_s1", run="Mixed_s1", training_seed=1, step=140000, exam=exam, seed=seed,
                    global_step=140000, exposure=70000,
                    starts=256, ticks=P.E.TICKS, batch=64, frames=f"{d}-{seed}")
        save(mixed / "exams" / d / exam / "Mixed_s1_140000", raw(d), meta)
    marks = P.C.marks(mixed)
    one = np.ones(256, np.int64)
    original = dict(starts(), slow_sq=one-1, combined_sq=one, fast=np.zeros(256, bool))
    use = np.arange(256) >= 100
    new = dict(original, slow_sq=use.astype(np.int64), fast=use)

    def write_forecast(pair, a):
        path, meta = pair
        row = P.E.measure(a, d)
        save(path, a, dict(meta, held={kind: row[kind] for kind in P.E.KINDS[d]}))
        return row

    def fill(summary, arm, row):
        for key, value in row.items():
            summary[f"{first}_{d}_{arm}_{key}"] = np.broadcast_to(value, (4, 2, 5, *np.shape(value)))

    for d in P.E.DOMAINS:
        old, current, candidate = raw(d, slice(100)), raw(d, slice(100, 200)), raw(d, slice(90))
        current["found"][:, :, 2] = False
        current["sq"] *= 9
        for first, seed, fmt in product(P.C.ORDERS, (1, 2), V.FORMATS):
            for switch, prediction, (path, meta), frozen, live in P.records(
                    out, previous, gates, first, fmt, seed, d, marks):
                if fmt == "Full":
                    save(path, original, meta)
                    a, b = write_forecast(frozen, old), write_forecast(live, current)
                    fill(before, "Before", a)
                    fill(before, "Ordinary", b)
                    fill(prior, "Frozen", a)
                    fill(prior, "Ordinary", b)
                    fill(prior, "Gate", dict(a, fast=0.))
                else:
                    save(switch[0], new, switch[1])
                    write_forecast(prediction, candidate)
    for root, summary in ((previous, before), (gates, prior)):
        np.savez(root / "worlds.npz", **summary)
        entries = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(root)}"
                   for p in root.rglob("*") if p.is_file()]
        (root / "SHA256RESULT").write_text("\n".join(entries))
    data = T.collect(out, previous, gates, marks)
    np.savez(out / "worlds.npz", **data)
    (out / "decisions.json").write_text(json.dumps(T.decisions(data)))
    V.recount(out, previous, mixed, gates)
    np.testing.assert_array_equal(data["Court_Diff4_court_Gate_ball"][..., 1], .95)
    np.testing.assert_array_equal(data["Discs_Old8_discs_Gate_lost"][..., 2], 156/256)
    # The same successful choices made with different Ordinary errors are invalid.
    bad, *_ = next(P.records(out, previous, gates, "Court", "Half", 1, "court", marks))
    save(bad[0], dict(new, slow_sq=new["slow_sq"]+1, combined_sq=one+1), bad[1])
    with pytest.raises(AssertionError, match="Court_Half_s1"):
        V.recount(out, previous, mixed, gates)


def synthetic():
    data = dict(sizes=[260, 130, 72, 72, 136, 136], ticks=V.C.HORIZONS)
    for first, fmt, domain in product(V.C.ORDERS, V.FORMATS, V.C.KINDS):
        prefix = f"{first}_{fmt}_{domain}_Gate_"
        data[prefix + "n"] = np.full((4, 2, 5), 100)
        scores = np.full((4, 2, 5), .5 if fmt == "Full" else 0.)
        scores[..., 1] = .50 if fmt == "Full" else .47
        data[prefix + V.C.KINDS[domain][0]] = scores
    return data


def test_every_pair_is_required_both_orders_ties_and_empty_set():
    data = synthetic()
    assert V.decisions(data)["smallest"] == ["Old4", "Diff4"]
    data["Court_Old4_discs_Gate_food"][2, 1, 1] = .46
    data["Court_Old4_court_Gate_ball"][..., 1] = .99
    result = V.decisions(data)
    assert result["smallest"] == ["Diff4"]
    assert result["Court"]["Old4"] == {"court_pp": 0., "discs_pp": 4., "worst_pp": 4., "pass": False}
    data["Discs_Diff4_court_Gate_ball"][3, 0, 1] = .46
    assert V.decisions(data)["smallest"] == ["Half"]
    for fmt in V.FORMATS[1:]:
        data[f"Discs_{fmt}_discs_Gate_food"][0, 1, 1] = .46
    assert V.decisions(data)["smallest"] == []


def test_summary_rejects_wrong_choice_share_and_wrong_shortfall(tmp_path):
    data = synthetic()
    data["Court_Half_court_fast"] = np.zeros((4, 2))
    report = V.decisions(data)
    (tmp_path / "decisions.json").write_text(json.dumps(report))
    np.savez(tmp_path / "worlds.npz", **data)
    V.verify(data, tmp_path)
    with pytest.raises(AssertionError):
        V.verify(dict(data, Court_Half_court_fast=np.ones((4, 2))), tmp_path)
    report["Court"]["Half"]["worst_pp"] = 2.99
    (tmp_path / "decisions.json").write_text(json.dumps(report))
    with pytest.raises(AssertionError):
        V.verify(data, tmp_path)
