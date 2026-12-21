"""Tasks 00235 and 00238. Synthetic team histories and forecast outcomes."""
import json

import numpy as np
import pytest
import torch

import pages_tables as T
from pages_teams import activity
from pages_train import schedule


def text_fields(correct):
    origins = np.tile(np.arange(23, 151), (4, 1))
    index = np.arange(128)[None, :, None]
    shape = (4, 128, 6)
    truth = np.broadcast_to((index % 2+1).astype(np.uint8), shape)
    page = origins[..., None]//16 == (origins[..., None]+np.array(T.HORIZONS))//16
    return dict(origins=origins, episodes=np.tile(np.arange(128)//8, (4, 1)), truth=truth,
                model=np.where(index < correct, truth, T.BLANK).astype(np.uint8),
                clear=np.broadcast_to(index < min(32, correct), shape), same_page=page,
                copy=np.where(page, T.BLANK, truth).astype(np.uint8), frequency=np.ones_like(truth),
                bigram=np.where(index < 96, truth, 3).astype(np.uint8))


def motion_fields(domain, correct):
    eligible = np.ones((4, 256, 1 if domain == "court" else 2, 3), bool)
    held = eligible.copy()
    held[:, 2*correct:] = False
    return dict(episodes=np.tile(np.arange(256)//16, (4, 1)), origins=np.tile(200+125*(np.arange(256)%16), (4, 1)),
                eligible=eligible, held=held, lost=~held)


def choices(folder, tick):
    result = {"selected": [0, 1, 2] if tick <= 180000 else [6, 7, 8]}
    if tick == 180000:
        result.update(court=[3, 4, 5], discs=[6, 7, 8], text=[9, 10, 11])
    if tick in (240000, 246000):
        result.update(original=[0, 1, 2])
    return result


def four(folder, tick):
    teams = {"selected": [0, 1, 3] if tick <= 180000 else [1, 2, 3]}
    if tick == 180000:
        teams.update(court=[0, 1, 2], discs=[0, 2, 3], text=[1, 2, 3])
    if tick in T.RETURN:
        teams.update(original=[0, 1, 3])
    return teams


def test_activity_and_selections_for_four_predictors(tmp_path):
    plan = schedule(2)
    (tmp_path / "info.json").write_text(json.dumps(dict(bank=4, episodes=plan)))
    starts = np.arange(300, 360)*500
    ids = np.tile([3, 0, 2, 1], (len(starts), 1))
    errors = np.zeros_like(ids)
    for i, t in enumerate(starts):
        errors[i, :3] = 2
        errors[i, T.DOMAIN.index(plan[t//500])] = 1
    # ID 1 always has the smallest error, but cannot win as the challenger.
    np.savez(tmp_path / "contests_180000.npz", ids=ids, errors=errors, origin=starts+23)
    np.savez(tmp_path / "training_180000.npz", ids=ids[:, :3], starts=starts)
    for tick in (180000, *T.RETURN):
        torch.save(dict(tick=tick, active=torch.tensor(four(None, tick)["selected"])), tmp_path / f"{tick}.pt")
    for rows in activity(tmp_path).values():
        for d, winner in zip(T.DOMAIN, [3, 0, 2], strict=True):
            row = rows[d]
            assert row["active"] == [row["updates"], 0, row["updates"], row["updates"]]
            assert len(row["wins"]) == 4 and row["wins"][winner] == sum(row["wins"]) == row["contests"]
    assert T.teams(tmp_path, 180000) == dict(selected=[0, 1, 3], court=[3, 0, 1], discs=[0, 1, 2], text=[2, 0, 1])
    for tick in T.RETURN:
        assert T.teams(tmp_path, tick) == four(None, tick)
    ids[0, 3] = 4
    np.savez(tmp_path / "contests_180000.npz", ids=ids, errors=errors, origin=starts+23)
    with pytest.raises(ValueError, match="outside"):
        activity(tmp_path)
    torch.save(dict(tick=0, active=torch.tensor([0, 1, 4])), tmp_path / "0.pt")
    with pytest.raises(ValueError, match="snapshot"):
        T.teams(tmp_path, 0)


def test_bank_metadata_and_table_bounds(tmp_path, monkeypatch):
    info = tmp_path / "info.json"
    for meta in ({}, {"bank": 20}, {"bank": 4}):
        info.write_text(json.dumps(meta))
        assert T.bank_size(tmp_path) == meta.get("bank", 20)
    monkeypatch.setattr(T, "teams", lambda folder, tick: {"selected": [0, 1, 4]})
    with pytest.raises(ValueError, match="forecast teams"):
        T.run(tmp_path, [0], {})
    info.write_text(json.dumps(dict(bank=5)))
    with pytest.raises(ValueError, match="bank size"):
        T.bank_size(tmp_path)
    for seed, size in enumerate((4, 20), 1):
        folder = tmp_path / f"Pages_s{seed}"
        folder.mkdir()
        (folder / "info.json").write_text(json.dumps(dict(bank=size)))
    with pytest.raises(ValueError, match="Mismatched"):
        T.tables(tmp_path, 180000)


def test_motion_averages_recordings_and_keeps_integer_counts():
    fields = motion_fields("court", 64)
    fields["eligible"][0, 128:] = fields["lost"][0, 128:] = False
    summary = T.motion(fields)
    assert summary["held"] == [.625]*3 and summary["lost"] == [.375]*3
    assert summary["n"] == [896]*3 and summary["hits"] == [512]*3
    assert summary["recordings"]["1001"]["held"] == [1.]*3


def test_revealed_cells_and_empty_subsets():
    fields = text_fields(96)
    model, copy = (T.text(fields, k) for k in ("model", "copy"))
    assert model["all"]["accuracy"] == [.75]*6
    assert model["all"]["legible"] == [.25]*6
    assert model["all"]["clear_correct"] == [128]*6
    assert model["all"]["blank"] == [128]*6
    assert T.text(fields, "frequency")["all"]["whitespace_accuracy"] == [1.]*6
    assert T.text(fields, "frequency")["all"]["nonspace_accuracy"] == [0.]*6
    assert copy["all"]["accuracy"] == [.0625, .125, .25, .5, 1., 1.]
    assert copy["same_page"]["accuracy"] == [0., 0., 0., 0., None, None]
    assert copy["new"]["accuracy"] == [0., 0., 0., 0., None, None]
    assert model["new"]["total"] == [480, 448, 384, 256, 0, 0]
    # A page crossing can leave a nontrivial target even if the old cell has ink.
    fields["copy"][:, :, -1] = 3
    assert T.text(fields, "copy")["new"]["total"][-1] == 512


def test_shared_membership_and_both_seed_rules():
    save = dict(teams=choices(None, 180000))
    save["teams"]["discs"] = save["teams"]["court"][::-1]
    for i, team in enumerate(T.DOMAIN):
        save[team] = dict(court=dict(held=[0., 1-i*.1, 0.]), discs=dict(held=[0., .5, 0.]),
                          text=dict(all=dict(accuracy=[.4])))
    spec = T.specialization(save)
    assert spec["court"]["gaps"]["discs"] == 0 and spec["court"]["identical"] == ["discs"]
    runs = {s: dict(acquisition=dict(gain=.02), specialization=spec,
                    retention={"240000": {"text": dict(weight_change=-.02, total_change=-.01)}})
            for s in ("Pages_s1", "Pages_s2")}
    check = T.checks(runs, 246000)
    assert not check["specialization"]["court"]
    assert check["text_acquired"] and check["text_decline"] == dict(selected=False, original=True)
    runs["Pages_s2"]["acquisition"]["gain"] = .019999
    check = T.checks(runs, 246000)
    assert not check["text_acquired"] and check["text_decline"] == dict(selected=None, original=None)


@pytest.mark.parametrize("size,chooser", [(20, choices), (4, four)])
def test_complete_summary_and_target_pairing(tmp_path, monkeypatch, size, chooser):
    monkeypatch.setattr(T, "teams", chooser)
    for seed in (1, 2):
        folder = tmp_path / f"Pages_s{seed}"
        folder.mkdir()
        if size == 4:
            (folder / "info.json").write_text(json.dumps(dict(bank=size)))
        for tick in T.STEPS:
            for label, ids in chooser(folder, tick).items():
                for d in T.DOMAIN:
                    if label == "selected":
                        n = {180000: 96, 240000: 64, 246000: 112}.get(tick, 32)
                    elif label == "original":
                        n = 80
                    else:
                        n = 96 if label == d else 64
                        if d == label == "text" and seed == 2:
                            n = 64
                    fields = text_fields(n) if d == "text" else motion_fields(d, n)
                    np.savez(folder / f"forecast_{tick}_{label}_{d}.npz",
                             recordings=T.OPEN, ids=ids, horizons=T.TIMES[d], **fields)
    for end in T.ENDS:
        T.tables(tmp_path, end)
    early, full = (json.loads((tmp_path / f"summary_{end}.json").read_text()) for end in T.ENDS)
    assert early["checks"]["text_acquired"]
    assert early["checks"]["text_decline"] == dict(selected=None, original=None)
    assert full["checks"]["text_decline"] == dict(selected=True, original=True)
    assert full["checks"]["specialization"] == dict(court=True, discs=True, text=False)
    assert full["baselines"] == early["baselines"]
    for name, run in full["runs"].items():
        assert run["acquisition"]["gain"] == .25
        assert run["acquisition"]["gaps"]["bigram"] == 0
        assert run["by_save"]["180000"] == early["runs"][name]["by_save"]["180000"]
        for d in T.DOMAIN:
            row = run["retention"]["240000"][d]
            assert (row["weight_change"], row["selection_change"], row["total_change"]) == (-.125, -.125, -.25)
            assert run["retention"]["246000"][d]["total_change"] == .125
        text = run["retention"]["240000"]["text"]
        assert text["selected_turnover"] == dict(n=512, initial=384, retained=256, lost=128, gained=0, final=256)
        assert text["nonspace"]["selected"]["lost"] == 64
        assert run["retention"]["246000"]["text"]["selected_turnover"]["gained"] == 64
    path = tmp_path / "Pages_s2/forecast_240000_original_text.npz"
    with np.load(path) as record:
        altered = dict(record)
    altered["truth"][0, 0, 0] = 3
    np.savez(path, **altered)
    with pytest.raises(ValueError, match="Unpaired"):
        T.tables(tmp_path, 246000)
