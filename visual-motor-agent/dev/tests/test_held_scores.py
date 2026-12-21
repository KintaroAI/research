"""Task 00240. Exercise matched pages, age-specific onsets and the persistence control."""
import hashlib
import json

import numpy as np
import pytest

import held_scores as H


def test_clear_nonspace_mode_and_whole_frames():
    truth = np.array([H.F.WHITESPACE+[3]*14, [4]*16], np.uint8)
    ids = truth.copy()
    ids[0, 2] = H.F.BLANK
    clear = ids != H.F.BLANK
    clear[1, 3] = False
    result = H.counts(truth, ids, clear)
    assert result == dict(total=32, correct=31, clear_correct=30, nonspace=30, nonspace_correct=29,
                          nonspace_clear_correct=28, blank=1, clear=30, mode_id=4, mode_count=16,
                          frame_total=2, frame_correct=1, frame_clear=0, frame_clear_correct=0)
    ids[:, :4], ids[:, 4:8] = 9, 3
    subset = H.counts(truth[:, :8], ids[:, :8], clear[:, :8])
    assert subset["mode_id"] == 3 and subset["mode_count"] == 8 and "frame_total" not in subset
    ids.fill(H.F.BLANK)
    assert H.counts(truth, ids, np.zeros_like(clear))["mode_id"] == H.F.BLANK


def test_paired_counts_repeat_only_the_previous_reference():
    truth = np.full((2, 16), 3, np.uint8)
    previous = truth.copy()
    previous[:, 8:] = 4
    new = np.broadcast_to(truth, (7, 2, 16)).copy()
    new[:, 0] = 4
    new[6, 0, :2] = 3
    held = dict.fromkeys(("plus7", "onset", "plus1"), (new, np.ones_like(new, bool)))
    row = H.compare(truth, previous, (previous, np.ones_like(truth, bool)), held)
    assert row["page"]["paired"] == dict(both=58, new_only=56, old_only=54, neither=56)
    assert row["first_8"]["ages"]["6"]["paired"] == dict(both=10, new_only=0, old_only=6, neither=0)
    assert row["page"]["previous"]["total"] == 32 and row["page"]["plus7"]["total"] == 224
    assert row["first_8"]["plus7"]["correct"] == 58


def test_onset_uses_one_distinct_position_per_age(tmp_path):
    out, previous = tmp_path / "hold", tmp_path / "old"
    (out / H.ARM).mkdir(parents=True)
    (previous / "Page").mkdir(parents=True)
    ids = np.broadcast_to(np.arange(8)[None, None, :, None], (7, 2, 8, 16))
    frames = H.D.pages(ids.ravel()).reshape(7, 2, 8, 64, 64)
    np.save(out / H.ARM / "optical.npy", frames)
    old = H.D.pages(np.full(2*32*16, 5, int)).reshape(2, 32, 64, 64)
    np.save(previous / "Page" / "optical.npy", old)
    (prior, flags), held = H.forecasts(out, previous, "optical", 2)
    assert (prior == 5).all() and flags.all()
    assert (held["plus1"][0] == 0).all() and (held["plus7"][0] == 6).all()
    for age in H.AGES:
        assert (held["onset"][0][age] == 6-age).all() and held["onset"][1][age].all()
    np.save(out / H.ARM / "optical.npy", frames[:, :, :7])
    with pytest.raises(ValueError, match="shape"):
        H.forecasts(out, previous, "optical", 2)


@pytest.fixture
def paired_exam(tmp_path, monkeypatch):
    n = 3
    x = (np.arange(n*56*16) % H.F.BLANK).astype(np.uint8).reshape(n, 56, 16)
    pixels = H.D.pages(x.ravel()).reshape(n, 56, 64, 64)
    ref = dict(history=pixels[:, :24], future=pixels[:, 24:], cells=np.tile(np.arange(16), (n, 32, 1)),
               starts=np.arange(n), recordings=np.full(n, 1001), last=x[:, 23, -1], truth=x[:, 24:])
    monkeypatch.setattr(H.D, "exam", lambda arm, corpus: ref)
    out, previous = tmp_path / "hold", tmp_path / "old"
    (out / H.ARM).mkdir(parents=True)
    (previous / "Page").mkdir(parents=True)
    stamps = {k+"_sha256": hashlib.sha256(ref[k].tobytes()).hexdigest() for k in ("history", "future")}
    (previous / "Page/exam.json").write_text(json.dumps(stamps))
    train = np.arange(65, dtype=np.uint8)
    monkeypatch.setattr(H.F, "characters", lambda *a: train)
    rows = {k: H.F.score(ref["truth"], ids, clear) for k, ids, clear in H.F.baselines(train, ref)}
    data = H.exam(None)
    for name in ("optical", *(f"forecast_{t}" for t in H.D.SAVES)):
        # vm-00224 forecasts hold the old page. The new model predicts the true frames.
        old = ref["future"] if name == "optical" else np.repeat(ref["history"][:, -1:], 32, axis=1)
        np.save(previous / "Page" / (name+".npy"), old)
        rows[name] = H.F.score(ref["truth"], *H.decode(old))
        np.save(out / H.ARM / (name+".npy"), data["future"])
    (previous / "summary.json").write_text(json.dumps(dict(arms=dict(Page=rows))))
    return out, previous, data


def test_optical_then_full_tables_and_reference_rejection(paired_exam):
    out, previous, _ = paired_exam
    early = H.tables(out, previous, None, optical_only=True)
    assert early["saves"] == [] and set(early["sources"]) == {"copy", "optical"}
    assert early == json.loads((out / "optical.json").read_text())
    final = H.tables(out, previous, None)
    assert final == json.loads((out / "summary.json").read_text())
    assert final["sources"]["optical"] == early["sources"]["optical"]
    assert final["saves"] == list(H.D.SAVES) and final["ages"] == list(range(7))
    assert set(final["controls"]) == {"frequency", "bigram"}
    for control in final["controls"].values():
        assert control["first_8"]["clear"] == 24 and control["page"]["clear"] == 48
    copy = final["sources"]["copy"]["page"]
    assert copy["plus1"]["correct"] == 6*48 and copy["plus1"]["total"] == 7*48
    assert copy["plus7"]["correct"] == copy["onset"]["correct"] == 0
    for p in H.AGES:
        assert copy["ages"][str(p)]["plus1"]["correct"] == (48 if p < 6 else 0)
    last = final["sources"]["forecast_48000"]["page"]
    assert last["paired"] == dict(both=0, new_only=7*48, old_only=0, neither=0)
    for key in ("plus7", "onset", "plus1"):
        assert last[key]["frame_clear_correct"] == 7*3
    # A report from an unpaired older forecast cannot be silently accepted.
    ref = previous / "summary.json"
    bad = json.loads(ref.read_text())
    bad["arms"]["Page"]["optical"]["frames"]["1"]["correct"] -= 1
    ref.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="Changed vm-00224 optical"):
        H.tables(out, previous, None, optical_only=True)


def test_held_clock_and_old_input_hash(paired_exam, monkeypatch):
    _, previous, data = paired_exam
    data["history"][2, 0, -1, 0, 0] ^= 1
    monkeypatch.setattr(H, "exam", lambda corpus: data)
    with pytest.raises(ValueError, match="age 2, tick 0"):
        H.inputs(previous, None)
    (previous / "Page/exam.json").write_text(json.dumps(dict(history_sha256="bad")))
    with pytest.raises(ValueError, match="vm-00224 history"):
        H.inputs(previous, None)
