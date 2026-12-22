"""Causal visit accounting, block thresholds and sampled timeline checks."""
import numpy as np
import pytest

import stream_live as L


def test_complete_nonoverlapping_blocks_only():
    ok = np.ones((47, 16), dtype=bool)
    ok[0, :13] = False  # 243/256, just under 95%
    ok[16, :12] = False  # 244/256
    assert L.first_95(ok[:31]) is None
    assert L.first_95(ok) == 64
    assert L.first_95(ok[16:]) == 32
    assert L.first_95(ok[:15]) is None


def test_pair_counts_and_trigger_after_four_predictions():
    visits = [dict(kind="N", start=0, stop=34), dict(kind="A", start=34, stop=70),
              dict(kind="N", start=70, stop=538)]
    truth = np.broadcast_to((np.arange(538) % 2)[:, None], (538, 16))
    early = truth.copy()
    early[:4] = 1-early[:4]
    early[71, :2] ^= 1
    early[-1, :] ^= 1
    predictions = dict(Learned=early, Retrieved=truth.copy())
    route = np.zeros(538, dtype=np.int8)
    route[:4] = route[34:70] = -1
    event = np.full_like(route, -1)
    event[3] = 0
    result = L.summarize(visits, route, event, truth, predictions)
    first, old, last = result["visits"]
    assert result["events"] == [dict(window=4, exposure=4, kind="N", slot=0)]
    assert first["first_route"] == -1 and first["arms"]["Learned"]["first_pair"]["hits"] == 0
    assert first["arms"]["Learned"]["first_16"]["hits"] == 224
    assert first["arms"]["Learned"]["first_95"] is None
    assert old["arms"] == {} and last["returning"] and last["prior"] == 34
    assert last["arms"]["Learned"]["first_pair"]["hits"] == 14
    assert last["arms"]["Learned"]["first_95"] == 32
    pooled = result["kinds"]["N"]
    assert pooled["windows"] == 502
    assert pooled["returns"] == {"-1": 0, "0": 1, "3": 0}
    assert pooled["arms"]["Learned"]["first_500"]["hits"] == 4000-32-2
    assert pooled["arms"]["Learned"]["full"]["hits"] == 4016-32-2-16
    assert pooled["arms"]["Learned"]["first_95"] == 64
    assert pooled["arms"]["Retrieved"]["first_500"]["pct"] == 100
    with pytest.raises(ValueError, match="different answers"):
        L.hits(np.zeros_like(truth), early)


def test_preview_indices_cover_events_boundaries_and_changes(tmp_path):
    visits = [dict(kind="A", start=0, stop=145), dict(kind="N", start=145, stop=350)]
    route = np.full(350, -1, dtype=np.int8)
    event = route.copy()
    event[148] = 0
    route[149:300] = 0
    index = L.indices(visits, route, event)
    assert index.tolist() == [0, 1, 2, 3, 125, 144, 145, 146, 147, 148, 149, 150, 250, 300, 349]
    path = tmp_path/"preview.npz"
    L.save(path, dict(index=index))
    L.save(path, dict(index=index))
    with pytest.raises(AssertionError):
        L.save(path, dict(index=index+1))
