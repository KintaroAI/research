"""Task 00212. Check the predeclared within-seed and world comparison."""
import json

import pytest

import returns_familiarity_summary as S


def fixture(seed, domain):
    last = "discs" if seed == 1 else "court"
    error = 10 if domain == last else 20
    history = [dict(tick=tick, fast_rms=.125, slow_rms=.5, slow_block_move=1.e-4 if i % 2 else None)
               for i, tick in enumerate((158000, 160000, 198000, 200000, 238000, 240000))]
    probes = []
    for j in range(4):
        for exposure in ("seen", "unseen"):
            seen = exposure == "seen"
            start = 118000 - j*2000 if seen else 120000 + j*2000
            timeline = [dict(step=k, slow_rmse=error*(1 if seen else 1.1) - k/64,
                             live_rmse=4 + k/32, fast_rms=.125 + k/128,
                             slow_move=k/10, slow_extra=k*(10 if seen else 11), fast_extra=k/16)
                        for k in (0, 1, 8, 32, 64)]
            probes.append(dict(segment=j, exposure=exposure, start=start, timeline=timeline))
    return dict(seed=seed, domain=domain, last=last, history=history, probes=probes[::-1])


def write_files(tmp_path):
    folder = tmp_path / "familiarity"
    folder.mkdir()
    for seed in (1, 2):
        for d in ("court", "discs"):
            (folder / f"{d}_s{seed}.json").write_text(json.dumps(fixture(seed, d)))
    return folder


def test_threshold_and_two_visit_orders(tmp_path, capsys):
    folder = write_files(tmp_path)
    S.main(["--out", str(tmp_path)])
    result = json.loads((folder / "summary.json").read_text())
    assert result["consistent_novelty"] and result["passing_groups"] == 4
    assert "4 of 4 groups" in capsys.readouterr().out
    assert result["groups"]["court_s1"]["visit"] == "switch"
    assert result["groups"]["discs_s2"]["visit"] == "switch"
    for g in result["groups"].values():
        assert g["passing_pairs"] == 4
        assert g["initial_slow_rmse_ratio"] == g["slow_extra_ratio"] == 1.10
    assert result["by_visit"]["switch"]["unseen"][0]["slow_rmse"] == 22
    assert result["by_visit"]["stay"]["unseen"][0]["slow_rmse"] == 11
    middle = result["by_visit"]["stay"]["seen"][3]
    assert middle["step"] == 32 and middle["slow_rmse_change"] == -.5
    assert middle["live_rmse_change"] == 1 and middle["fast_rms"] == .375
    for seed, order in (("1", ["court", "discs"]), ("2", ["discs", "court"])):
        phases = result["history"][seed]
        assert [row["last"] for row in phases] == order * 3
        assert all(row["fast_to_slow"] == .25 for row in phases)
        assert [row["slow_block_move"] for row in phases] == [None, 1.e-4]*3


@pytest.mark.parametrize("key,index", [("slow_rmse", 0), ("slow_extra", -1)])
def test_ratio_of_means_and_every_group_required(tmp_path, key, index):
    folder = write_files(tmp_path)
    raw = fixture(1, "discs")
    # Three large ratios cannot outweigh one pair with much larger absolute values.
    for probe in raw["probes"]:
        old, new = ((100, 100) if probe["segment"] == 3 else (1, 2))
        probe["timeline"][index][key] = old if probe["exposure"] == "seen" else new
    (folder / "discs_s1.json").write_text(json.dumps(raw))
    summary = S.summarize(folder)
    group = summary["groups"]["discs_s1"]
    ratio = "slow_extra_ratio" if key == "slow_extra" else "initial_slow_rmse_ratio"
    assert group[ratio] == pytest.approx(106 / 103)
    assert group["passing_pairs"] == 3 and not group["passes"]
    assert summary["passing_groups"] == 3 and not summary["consistent_novelty"]


def test_inclusive_decimal_boundary():
    seen = [dict(slow_rmse=3, slow_extra=3)]
    unseen = [dict(slow_rmse=3.3, slow_extra=3.3)]
    assert S.comparison(seen, unseen)["passes"]
    unseen[0]["slow_rmse"] = 3.29999
    assert not S.comparison(seen, unseen)["passes"]


def test_no_denominator_is_not_a_pass(tmp_path):
    folder = write_files(tmp_path)
    raw = fixture(2, "court")
    for probe in raw["probes"]:
        if probe["exposure"] == "seen":
            probe["timeline"][-1]["slow_extra"] = 0
    (folder / "court_s2.json").write_text(json.dumps(raw))
    group = S.summarize(folder)["groups"]["court_s2"]
    assert group["slow_extra_ratio"] is None and not group["passes"]


@pytest.mark.parametrize("change", [
    lambda doc: doc.update(seed=2),
    lambda doc: doc.update(last="court"),
    lambda doc: doc["history"][1].update(slow_block_move=None),
    lambda doc: doc["history"][1].update(slow_rms=.2),
    lambda doc: doc["probes"].pop(),
    lambda doc: doc["probes"].__setitem__(1, doc["probes"][0]),
    lambda doc: doc["probes"][0].update(start=0),
    lambda doc: doc["probes"][0]["timeline"].pop(),
    lambda doc: doc["probes"][0]["timeline"][0].update(fast_extra=1),
    lambda doc: doc["probes"][0]["timeline"][2].update(step=32),
    lambda doc: doc["probes"][0]["timeline"][2].update(fast_rms=float("nan")),
    lambda doc: doc["probes"][0]["timeline"][2].pop("slow_extra"),
])
def test_reject_damaged_groups(tmp_path, change):
    folder = write_files(tmp_path)
    raw = fixture(1, "discs")
    change(raw)
    (folder / "discs_s1.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="discs_s1.json"):
        S.main(["--out", str(tmp_path)])
    assert not (folder / "summary.json").exists()
