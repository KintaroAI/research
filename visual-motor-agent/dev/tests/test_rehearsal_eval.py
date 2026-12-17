"""Two-world exposures, fixed switch references and independently counted decisions."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
import rehearsal_check as C
import rehearsal_eval as A


def test_sources_and_slots(tmp_path):
    args = A.parser("").parse_args(["shared", "--out", str(tmp_path)])
    marks = {d: {k: "hash" for k in A.E.EXAMS} for d in A.E.DOMAINS}
    for d in A.E.DOMAINS:
        assert A.source(args, d, "Mask", 2) == A.E.DATA / "exp_00180" / d / "Mask_s2"
        for tick in range(70000, 120001, 10000):
            path, record = next(A.records(tmp_path, d, "Mask", 2, tick, marks))
            assert record["step"] == record["exposure"] == tick
            assert record["global_step"] == tick * 2 and path.name == f"Mask_s2_{tick}"
            for arm in ("Shared", "Mixed"):
                _, ref = next(A.records(tmp_path, d, arm, 2, tick*2, marks))
                assert ref["global_step"] == ref["step"] == 2*tick and ref["exposure"] == tick
            for order in ("Court", "Discs"):
                for rate in (0, 1, 5, 10):
                    arm = order + str(rate)
                    _, meta = next(A.records(tmp_path, d, arm, 1, tick*2, marks))
                    assert meta["exposure"] == (120000 if d == order.lower() else tick*2 - 120000)
    with pytest.raises(ValueError):
        next(A.records(tmp_path, "discs", "Court", 2, 120000, marks))
    with pytest.raises(ValueError):
        next(A.records(tmp_path, "court", "Shared", 1, 120000, marks))


def test_exact_threshold_and_fixed_reference():
    data = {}
    for arm in A.GROUPS["rehearsal"]:
        for d in A.domains(arm):
            shape = (4, 2, len(A.steps(arm)), 5)
            for field in ("food", "centre") if d == "discs" else ("ball",):
                data[f"{d}_{arm}_{field}"] = np.full(shape, .25)
            data[f"{d}_{arm}_n"] = np.full(shape, 200)
    data["court_Court1_ball"][:3, :, 2, 1] = .43
    data["discs_Discs0_centre"][:, :, :, 2] = .1
    decisions = A.decisions("rehearsal", data)
    assert len(decisions) == 90
    for ref in ("Court0", "Court"):
        row = decisions[f"court Court1 minus {ref} ball +16"]
        assert row["verdict"] == "ahead"
        assert row["omissions"] == ["ahead"]*2 + ["unresolved"] + ["ahead"]*3
    assert decisions["discs Discs0 minus Discs centre +32"]["verdict"] == "behind"
    assert "court Discs0 minus Discs ball +32" not in decisions
    data["court_Court1_n"][0, 0, 1, 1] = 199
    with pytest.raises(AssertionError):
        A.decisions("rehearsal", data)


@pytest.mark.parametrize("study", ["shared", "rehearsal"])
def test_summary_and_recount_without_real_exams(tmp_path, study, monkeypatch, capsys):
    args = SimpleNamespace(study=study, out=tmp_path, mixed=tmp_path)
    marks = {d: {k: "hash" for k in A.E.EXAMS} for d in A.E.DOMAINS}
    monkeypatch.setattr(A, "marks", lambda root: marks)
    e = np.repeat(np.arange(16), 16)
    s = np.tile(A.E.W.STARTS, 16)
    for arm in A.GROUPS[study]:
        for d in A.domains(arm):
            kinds = np.array(list(A.E.KINDS[d]) * (2 if d == "discs" else 1))
            dist = np.full((len(kinds), 256, 5), 2.)
            if d == "court":
                dist[0, :20] = np.nan
            arrays = dict(e=e, s=s, ticks=A.E.TICKS, kinds=kinds, dist=dist,
                          found=np.isfinite(dist), sq=np.full((256, 5), 4096.))
            if d == "discs":
                arrays.update(cdist=dist+1, cfound=arrays["found"])
            held = {k: [1.]*5 for k in kinds}
            for seed in (1, 2):
                for step in A.steps(arm):
                    for path, meta in A.records(tmp_path, d, arm, seed, step, marks):
                        A.E.save(path, arrays, dict(meta, held=held))
    summary = A.collect(args, marks)
    assert np.all(summary["court_" + ("Shared" if study == "shared" else "Discs0") + "_n"] == 236)
    labels = A.decisions(study, summary)
    assert len(labels) == (18 if study == "shared" else 90)
    np.savez_compressed(tmp_path / "worlds.npz", **summary)
    (tmp_path / "decisions.json").write_text(json.dumps(labels))
    A.report(study, summary, labels)
    assert "by checkpoint" in capsys.readouterr().out
    C.recount(args)
    path.with_suffix(".npz").write_bytes(b"broken")
    with pytest.raises(ValueError, match="damaged"):
        A.collect(args, marks)
