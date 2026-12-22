"""Task 00317. Verify repeated choices, shared prefixes and the transfer decision."""
import json

import numpy as np
import pytest

import reorder_check as R


def log():
    scores = np.zeros((1632, 3, 2), np.float32)
    scores[:, :, 0] = [1, 2, 3]
    scores[480, :, 0] = [1, .75, .75]  # Exactly 25%, tie on the challenger.
    scores[481:672, :, 0] = [1, .5, .75]
    scores[672:, :, 0] = [.4, 1., 2.]
    return dict(scores=scores, chosen=R.A.decisions("Quarter", scores))


def test_trace_replays_strict_margins_and_counts_boundary_offers(tmp_path):
    root = tmp_path/"Quarter"
    root.mkdir()
    hashes = np.zeros((1632, 32), np.uint8)
    data = log()
    data.update(losses=np.zeros((1632, 469, 2), np.float32), sha256=hashes)
    np.savez(root/"training.npz", **data)
    result = R.writers(R.trace(root, hashes))
    assert not result["distinct"] and result["first_D"] == 0
    assert result["offers"] == 3 and result["switches"] == 2 and result["held"] == 1
    visit = result["visits"][1]
    assert visit["episodes"] == [1, 191, 0] and visit["switches"] == 1
    assert visit["offers"] == 2 and visit["held"] == 1
    assert result["visits"][2]["switches"] == 0 and result["visits"][2]["offers"] == 1
    first = result["handoffs"][0]
    assert first["best"] == 1 and first["chosen"] == first["previous"] == 0
    assert first["tick"] == 240000 and first["reduction_pct"] == 25
    assert R.A.decisions("Three", data["scores"])[480] == 1
    assert R.A.decisions("Half", data["scores"])[481] == 0
    data["chosen"][480] = 1
    np.savez(root/"training.npz", **data)
    with pytest.raises(AssertionError):
        R.trace(root, hashes)


def test_all_pairs_include_divergence_evidence_but_exclude_subsequent_updates():
    logs = {arm: dict(chosen=np.array([0, 1, k%2]), scores=np.arange(3),
                      losses=np.array([0, 1, k%2])) for k, arm in enumerate((*R.ARMS, *R.B.ARMS))}
    lengths = R.prefixes(None, logs, saves=())
    assert len(lengths) == 5 and all(len(d) == 4 for d in lengths.values())
    assert lengths["Near"]["Three"] == 2 and lengths["Three"]["Surprise"] == 3
    logs["Near"]["scores"][2] = 99
    with pytest.raises(AssertionError):
        R.prefixes(None, logs, saves=())
    logs["Near"]["scores"][2] = 2
    logs["Quarter"]["losses"][1] = 99
    with pytest.raises(AssertionError):
        R.prefixes(None, logs, saves=())


def test_saved_state_and_forecast_parity_through_last_shared_tick(tmp_path):
    folders = {k: tmp_path/k for k in ("Three", "Near")}
    logs = {}
    for i, (k, folder) in enumerate(folders.items()):
        folder.mkdir()
        logs[k] = dict(chosen=np.array([0, i]), scores=np.arange(2), losses=np.array([0, i]))
        save = np.savez_compressed if i else np.savez
        for name in ("500.npz", "test_500.npz"):
            save(folder/name, x=np.zeros((2,), np.float32))
    assert R.prefixes(folders, logs, saves=(500, 1000))["Three"]["Near"] == 1
    for name in ("500.npz", "test_500.npz"):
        path = folders["Three"]/name
        np.savez(path, x=np.ones((2,), np.float32))
        with pytest.raises(ValueError):
            R.prefixes(folders, logs, saves=(500, 1000))
        np.savez(path, x=np.zeros((2,), np.float32))


def reading_rows(joint, miss=()):
    rows = {}
    for t in R.SAVES:
        pct = dict(A=89., D=80., Discs=45., poison=38., joint=joint if t>=264000 else 0.)
        if t in miss:
            pct["D"] = 79.99
        rows[str(t)] = dict(auto=pct, passed=R.A.joint_scores.passes(dict(pct=pct)))
    return rows


def test_sustained_gate_and_recovery_include_every_required_reading():
    assert len(R.SAVES) == 46 and R.REQUIRED[0] == 264000
    result = R.retention(reading_rows(70))
    assert result["sustained"] and result["first_pass"] == 264000
    assert result["mean_joint"] == 70 and result["recovered"] is None
    assert result["worst"]["joint"]["tick"] == 240500
    assert result["worst_required"]["joint"]["tick"] == 264000
    result = R.retention(reading_rows(70, (264000, 336500)))
    assert not result["sustained"] and result["all_ends"] and result["recovered"] == 339000
    assert result["failed"] == [264000, 336500]
    assert R.retention(reading_rows(70, (816000,)))["recovered"] is None


def test_only_quarter_advances_and_gain_is_over_three():
    arms = {arm: R.retention(reading_rows(joint)) for arm, joint in zip(R.ARMS, (60, 70, 90))}
    refs = {arm: R.retention(reading_rows(joint)) for arm, joint in zip(R.B.ARMS, (65, 80))}
    answer = R.decision(arms, refs, {})
    assert answer["advance"] and answer["arms"]["Quarter"]["gain"] == 10
    assert answer["arms"]["Quarter"]["versus"] == {"Near": 5, "Surprise": -10}
    arms["Quarter"] = R.retention(reading_rows(69.999))
    assert not R.decision(arms, refs, {})["advance"]
    arms["Quarter"] = R.retention(reading_rows(95, (264000,)))
    assert not R.decision(arms, refs, {})["advance"]


def test_checkpoint_metadata_has_no_margin_in_three(tmp_path):
    source = {"tick": 960000}
    for arm in R.ARMS:
        folder = tmp_path/arm
        folder.mkdir()
        info = dict(arm=arm, source=source, seed=1, motion_seed=2, model={}, visits=R.B.VISITS,
                    saves=R.SAVES, lr=3.e-5, prior_updates=900480, frames_sha256=R.B.TAPE,
                    base_sha256=R.F.SHA256, device="unit", torch="test", cuda="test")
        if arm in R.MARGINS:
            info["margin"] = R.MARGINS[arm]
        path = folder/"info.json"
        path.write_text(json.dumps(info))
        assert R.metadata(folder, source, {})["device"] == "unit"
        info["margin"] = 0.
        path.write_text(json.dumps(info))
        with pytest.raises(ValueError):
            R.metadata(folder, source, {})


def test_readout_uses_raw_costs_without_inheriting_writer(tmp_path, monkeypatch):
    path = tmp_path/"test_0.npz"
    monkeypatch.setattr(R.S, "SIZES", (385, 385, 2))
    data = {}
    for w, n in zip(R.S.WORLDS, R.S.SIZES):
        loss = np.ones((3, n, 2), np.float32)
        loss[1, 0] = [.9, 1.]
        data[w+"_loss"] = loss
        data[w+"_choice"] = loss.sum(-1).argmin(0).astype(np.uint8)
        data[w+"_pixels"] = np.zeros((3, n, 64, 64), np.uint8)
        data[w+"_sample"] = np.zeros((3, 1 if w == "Discs" else 2, 8, 64, 64), np.uint8)
    rows = {name: dict(pct=dict.fromkeys(R.S.WORLDS, i))
            for i, name in enumerate((*R.A.NAMES, "Auto", "Informed"))}
    called = []
    monkeypatch.setattr(R.W, "decode", lambda *args: None)
    monkeypatch.setattr(R.W, "recount", lambda row, ids, *args: called.append(ids["A"][:2].tolist()))
    np.savez(path, **data)
    R.reading(path, rows, {}, {})
    assert called == [[0, 0], [1, 1], [2, 2], [2, 2], [1, 0]]
    data["A_choice"][1] = 1
    np.savez(path, **data)
    with pytest.raises(AssertionError):
        R.reading(path, rows, {}, {})
