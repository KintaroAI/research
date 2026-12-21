"""Task 00235. Synthetic forecast outcomes only, with no recording or checkpoint access."""
import json

import numpy as np
import pytest

import pages_tables as T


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


def test_complete_summary_and_target_pairing(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "teams", choices)
    for seed in (1, 2):
        folder = tmp_path / f"Pages_s{seed}"
        folder.mkdir()
        for tick in T.STEPS:
            for label, ids in choices(folder, tick).items():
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
