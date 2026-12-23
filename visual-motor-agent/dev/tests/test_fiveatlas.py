from hashlib import sha256

import numpy as np
import pytest

from fiveatlas import MODELS, FIELDS, Source, forecast_trace, page, readings, sequence, triples


def test_manifest_checks_only_requested_files(tmp_path):
    root = tmp_path/"exp_00372"
    root.mkdir()
    digest = sha256(b"ok").hexdigest()
    (root/"SHA256RESULT").write_text(f"{digest}  training.npz\n")
    source = Source(tmp_path)
    with pytest.raises(KeyError):
        source.read(372, "absent")
    with pytest.raises(FileNotFoundError):
        source.read(372, "training.npz")
    f = root/"training.npz"
    f.write_bytes(b"ok")
    assert source.read(372, "training.npz") == b"ok"
    f.write_bytes(b"oops")
    with pytest.raises(ValueError):
        source.read(372, "training.npz")


def test_eligible_models_cannot_cover_two_roles_at_once():
    models = [[87, 6, 0, 58], [5, 85, 0, 60], [7, 7, 2, 35]]
    d = dict(pairs=[[0,1]], food=[0,1], all_three=False)
    assert triples(d, models) == set()
    d["all_three"] = True
    with pytest.raises(ValueError):
        triples(d, models)
    models[2][3] = 45
    d["food"].append(2)
    assert triples(d, models) == {(0,1,2)}


def trial():
    def sample(a, d, j):
        return dict(pct=dict(zip(FIELDS, (a,d,j,50,55))))
    runs, groups = {}, {}
    for tick in [0, 500, 1000, 1500]:
        good = 0 if tick < 1500 else 3
        ok = tick != 500
        row = {name:sample(90 if i == good else 10, 86 if i == 1 else 7, 1)
               for i, name in enumerate(MODELS)}
        row["Auto"] = sample(85 if ok else 12, 87, 74 if ok else 1)
        row["Auto"]["choice"] = dict(A=[435,461,0,0,0], D=[0,896,0,0,0], Discs=[0,0,1024,0,0])
        runs[str(tick)] = row
        groups[str(tick)] = dict(pairs=[[good,1]], food=list(range(5)), all_three=True)
    return dict(rows=runs, distinct=groups, first_pass=0, old_failures=[500],
                late_failures=[], all_three=True)


def test_recovery_and_changing_trio():
    x = trial()
    y = readings(x, 1000, [0,500,1000,1500])
    assert y["first"] == 0 and not y["pass"] and y["persistent"] == []
    assert [p["ok"] for p in y["scores"]] == [True,False,True,True]
    assert y["trios"] == 0
    assert y["scores"][0]["auto"][0] == 85
    assert y["scores"][0]["models"][0][0] == 90
    assert y["scores"][0]["selections"][1] == [461,896,0]
    x["old_failures"] = []
    with pytest.raises(ValueError):
        readings(x, 1000, [0,500,1000,1500])


def test_issued_predictions_are_not_retroactively_swapped():
    assert sequence(np.array([0,3,4])) == "145"
    with pytest.raises(ValueError):
        sequence(np.array([5]))
    labels = np.array([2]*32+[0]*16+[1]*16, dtype=np.uint8)
    log = dict(chosen=np.array([4,0,1]), active=np.array([0,4,0]),
               writes=np.array([4]+[5]*15+[0]+[5]*15+[1]))
    sample = dict(mse=.005, copy_mse=.02, hits=3, cells=4)
    arm = dict(updates=[1,1,0,0,1,30], changes=2, within=0,
               by_world=dict(A=sample, D=sample, Discs=sample))
    result = forecast_trace(arm, log, labels, 16)
    assert (result["trace"], result["clips"], result["updates"]) == ("ADM", "151", 3)
    assert result["pure"] == [75,75]
    log["active"][1] = 0
    with pytest.raises(ValueError):
        forecast_trace(arm, log, labels, 16)


def test_offline_page_contains_only_escaped_data(tmp_path):
    target = tmp_path/"comparison.html"
    page([dict(method="</script>")], target)
    raw = target.read_text()
    assert "__FIVE_RECORDS__" not in raw
    assert r"\u003c/script>" in raw and "https://" not in raw


def test_visit_alignment_keeps_short_excursions_separate():
    from fiveatlas import visits
    labels = np.array([2]*48+[1]*5+[2]*43+[0]*64, dtype=np.uint8)
    result = visits(labels, np.arange(31,160,16), np.array([0,0,1,1,2,2,0,1,1]),
                    np.array([0,1,1,2,2,0,1,1,1]))
    assert result["A"] == dict(total=2, eligible=2, single=[1,0,1,0,0], mixed=0, pairs=1, switches=1)
    assert result["Discs"] == dict(total=1, eligible=0, single=[0]*5, mixed=0, pairs=0, switches=0)
    assert result["D"] == dict(total=1, eligible=1, single=[0]*5, mixed=1, pairs=2, switches=0)


def test_training_repeat_must_cover_every_output(tmp_path):
    from fiveatlas_repeat import verify
    folder = tmp_path/"new"
    folder.mkdir()
    digest = sha256(b"ok").hexdigest()
    (tmp_path/"SHA256RESULT").write_text(f"{digest}  run.log\n{digest}  src/x.py\n{digest}  output\n")
    with pytest.raises(ValueError):
        verify(tmp_path, folder)
    f = folder/"output"
    f.write_bytes(b"ok")
    assert verify(tmp_path, folder)["matched"] == 1
    f.write_bytes(b"bad")
    with pytest.raises(ValueError):
        verify(tmp_path, folder)
