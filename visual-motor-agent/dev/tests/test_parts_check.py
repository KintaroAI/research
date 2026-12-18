"""Task 00208. Check component provenance, paired thresholds, references and storage."""
from itertools import product
import hashlib
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import consolidation_check as A
import parts as P
import parts_check as C
import parts_tables as T
from test_gate_check import raw


SIZES = {"eye": 11, "predictor": 17, "hand": 7}


def test_assembly_checks_every_named_parameter():
    # State dictionary order differs from the requested encoder, predictor, decoder order.
    names = ("eye.conv.weight", "hand.bias", "predictor.out.weight", "predictor.norm.bias")
    old = {key: torch.zeros(2) for key in names}
    new = {key: torch.ones(2) for key in names}
    for mask in C.MASKS:
        result = {name: (old if choice == "F" else new)[name].clone()
                  for name, choice in zip(names, (mask[0], mask[2], mask[1], mask[1]), strict=True)}
        C.assembly(result, old, new, mask)
        result["predictor.norm.bias"][1] += 1e-5
        with pytest.raises(AssertionError, match="predictor.norm.bias"):
            C.assembly(result, old, new, mask)
        del result["predictor.norm.bias"]
        with pytest.raises(ValueError):
            C.assembly(result, old, new, mask)


def test_exact_gain_and_one_weak_cell():
    n = np.array([[100, 100], [200, 200], [100, 100], [200, 200]])
    base, goal = n // 10, 16 * n // 100
    candidate = 13 * n // 100
    assert C.skill(candidate, base, goal, n) == (True, True)
    candidate[0, 0] -= 1
    assert C.skill(candidate, base, goal, n) == (True, False)
    candidate[1, 1] -= 1
    # Each seed independently clears three, only two recordings clear both.
    assert C.skill(candidate, base, goal, n) == (False, False)
    assert C.skill(goal + 20, base, goal, n) == (True, True)


def test_only_20k_and_16_affect_decisions():
    data = {}
    for first, mask, d in product(A.ORDERS, C.MASKS, A.KINDS):
        prefix = f"{first}_{mask}_{d}_"
        shape = (4, 2, 2, 5)
        data[prefix+"n"] = np.full(shape, 200)
        scores = np.zeros(shape)
        # Frozen encoder restores, updated decoder learns. Both need to be present.
        if (mask[0] == "F" if first.lower() == d else mask[2] == "U"):
            scores[:, :, -1, 1] = .40
        data[prefix+A.KINDS[d][0]] = scores
    results = C.decisions(data, SIZES)
    assert results == T.conclusions(data, SIZES)
    for r in results.values():
        assert r["FFF"]["extra"] == 35 and r["FFF"]["restore"] and not r["FFF"]["both"]
        assert r["UUU"]["extra"] == 0 and not r["UUU"]["restore"] and r["UUU"]["new_close"]
        assert r["FUU"]["extra"] == 11 and r["FFU"]["extra"] == 28
        assert {key for key in r if r[key]["both"]} == {"FUU", "FFU"}
    data["Court_FUU_discs_food"][0, 1, 1, 1] = .365
    r = C.decisions(data, SIZES)["Court"]["FUU"]
    assert r["restore"] and r["new_gain"] and not r["new_close"] and not r["both"]
    data["Discs_FUU_discs_n"][1, 1, 1, 1] -= 1
    with pytest.raises(AssertionError):
        C.decisions(data, SIZES)


def test_synthetic_archive_with_two_reference_ages(tmp_path, monkeypatch):
    out, previous, mixed = (tmp_path / key for key in ("out", "previous", "mixed"))
    marks = {d: {name: f"{d}-{name}" for name in P.E.EXAMS} for d in P.E.DOMAINS}
    for d, (name, seed) in product(P.E.DOMAINS, P.E.EXAMS.items()):
        meta = dict(domain=d, run="Mixed_s1", training_seed=1, step=140000, exam=name, frames=marks[d][name],
                    seed=seed, starts=256, batch=64, ticks=P.E.TICKS)
        P.E.save(mixed / "exams" / d / name / "Mixed_s1_140000", raw(d), meta)

    weights = {(first, seed, step): [f"{first}-{seed}", str(step)]
               for first, seed, step in product(P.C.ORDERS, (1, 2), P.STEPS)}
    monkeypatch.setattr(P, "sources", lambda root, *args: weights[args])
    monkeypatch.setattr(C, "components", lambda *args: (weights, SIZES))
    prior = dict(steps=A.STEPS, ticks=P.E.TICKS)
    for first, d, mask, seed, step in product(P.C.ORDERS, P.E.DOMAINS, P.MASKS, (1, 2), P.STEPS):
        if mask == "FFF" and step == 20000:
            continue
        age = 0 if mask == "FFF" else step
        a = raw(d, slice(25*mask.count("F") + age//1000))
        row = P.E.measure(a, d)
        held = {kind: row[kind] for kind in P.E.KINDS[d]}
        for path, meta in P.records(out, previous, first, mask, seed, step, d, marks, weights[first, seed, step]):
            P.E.save(path, a, dict(meta, held=held))
        if mask in ("FFF", "UUU"):
            arm = "Before" if mask == "FFF" else "Ordinary"
            k = 0 if age == 0 else A.STEPS.index(age)
            for field, value in row.items():
                key = f"{first}_{d}_{arm}_{field}"
                if key not in prior:
                    prior[key] = np.zeros((4, 2, 1 if age == 0 else 5, 5))
                prior[key][:, seed-1, k] = value
    np.savez(previous / "worlds.npz", **prior)
    hashes = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(previous)}"
              for p in previous.rglob("*") if p.is_file()]
    (previous / "SHA256RESULT").write_text("\n".join(hashes))
    data = T.read(out, previous, marks)
    np.savez(out / "worlds.npz", **data)
    (out / "decisions.json").write_text(json.dumps(T.conclusions(data, SIZES)))
    C.recount(out, previous, mixed)
    target = out / "exams/court/work/Court_FFU_s1_2000.json"
    target.write_text(json.dumps(dict(json.loads(target.read_text()), weights=["wrong", "age"])))
    with pytest.raises(AssertionError, match="Court_FFU_s1_2000"):
        C.recount(out, previous, mixed)
