"""CPU checks for task 00195's separate elapsed-time comparison."""
import json

import pytest

pytest.importorskip("torch")
import rollout_time as T


def test_nearest_real_save_and_tie(tmp_path):
    run = tmp_path / "Quad_s1"
    run.mkdir()
    run.with_suffix(".status").write_text("0\n")
    # Metrics every 1k, training saves every 10k, original scoring every 20k.
    records = [dict(step=t, time=t/1000) for t in range(1000, 240001, 1000)]
    (run / "metrics.jsonl").write_text("".join(json.dumps(row)+"\n" for row in records))
    for tick in T.SAVES:
        (run / f"ckpt_{tick:08d}.pt").write_bytes(b"x")
    times = T.timings(run)
    assert list(times) == list(T.SAVES)
    choices = T.select({"Quad": times, "Eight": {240000: 88}, "Mask": {230000: 86, 240000: 91}})
    assert choices["Quad"] == dict(step=90000, seconds=90, budget=88, total=240)
    assert choices["Mask"]["step"] == 230000
    assert T.select({"Quad": times, "Eight": {240000: 95}})["Quad"]["step"] == 90000
    (run / "metrics.jsonl").write_text("".join(json.dumps(row)+"\n" for row in records if row["step"] != 90000))
    with pytest.raises(ValueError):
        T.timings(run)


def test_separate_forecasts_and_equal_recording_weights(tmp_path):
    out, old = tmp_path / "exp_00181", tmp_path / "exp_00180/court"
    assert T.location(old, out, "court", "Mask_s1", 240000, "work") == old / "exams/work/Mask_s1_240000"
    for name in ("Quad", "QuadFirst"):
        assert T.location(out / "court", out, "court", name+"_s1", 90000, "work") == (
            out / "elapsed/court/exams/work" / f"{name}_s1_90000")
    scores = {name: [float(i == 0)]*5 for i, name in enumerate(T.F.EXAMS)}
    row = dict(world="court", seed=1, arm="QuadFirst", budget=120, step=90000, seconds=125, scores=scores)
    assert "| court | 1 | QuadFirst | 2.00 | 90000 | 2.08 |" + " 25.00 |"*5 in T.table([row])
