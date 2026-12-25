"""Task 00444. Reject accidental changes to the fresh control and its comparison."""
import json

import numpy as np
import pytest

import cursorfade_verify
import cursorteach_control_verify as audit


def configs():
    old = dict(arm="Explorer", parent="practice", number=423, device="RTX 4090",
               vision=audit.V.shared_vision.SHA256, ticks=list(audit.TICKS),
               updates=100000, clock=200000, seed=43701, light_seed=43702,
               lr=.000003, alpha=.18, half_life=4)
    return dict(old, number=429, device="RTX 3090"), old


@pytest.mark.parametrize("key,value", [
    ("device", "RTX 4090"), ("arm", "Control"), ("teacher_rate", 0.),
    ("lr", 4.5e-6), ("half_life", 5), ("seed", 43702), ("parent", "other"),
    ("alpha", 0.), ("temperature", .1), ("clock", 100000),
])
def test_only_number_and_card_change(key, value):
    new, old = configs()
    audit.settings(new, old, "practice")
    new[key] = value
    with pytest.raises(ValueError, match="configuration"):
        audit.settings(new, old, "practice")


def test_report_roundoff_without_treating_as_identity():
    ref = np.array([3., 4., 0.], np.float32)
    current = ref.copy()
    current[2] = 1.e-8
    report = audit.difference(current, ref)
    assert report == dict(changed=1, maximum=float(current[2]), relative=float(current[2])/5)
    assert audit.difference(current, np.zeros_like(ref))["relative"] is None
    with pytest.raises(ValueError, match="Mismatched"):
        audit.difference(current, ref[:1])


def records():
    actions = np.array(list("RDC"), "S1")
    before = np.array([[0, 7, 5], [1, 7, 5], [7, 7, 5]], np.uint8)
    after = np.array([[1, 7, 5], [7, 7, 5], [7, 10, 6]], np.uint8)
    return dict(actions=actions, proposed=actions.copy(), before=before, after=after,
                familiarity=np.zeros((3, 5)), reset=np.array([True, False, False]),
                repeated=np.zeros(3, bool))


def test_different_world_allowed_only_after_different_command():
    actual, reference = records(), records()
    assert audit.paired(actual, reference, frozen=False) == 3
    actual["actions"][1] = b"R"
    actual["before"][2, 0] = actual["after"][1, 0] = 2
    assert audit.paired(actual, reference, frozen=True) == 1
    actual["before"][1, 1] = 10
    with pytest.raises(ValueError, match="shared before"):
        audit.paired(actual, reference, frozen=True)


def test_frozen_and_control_must_agree_on_first_action():
    actual, reference = records(), records()
    actual["actions"][0] = b"L"
    with pytest.raises(ValueError, match="initial action"):
        audit.paired(actual, reference, frozen=True)


def test_control_schedule_and_optimizer_are_bound_to_weights(tmp_path, monkeypatch):
    for module in (audit, cursorfade_verify):
        monkeypatch.setattr(module, "WIDTH", 2)
    (tmp_path/"weights").mkdir()
    (tmp_path/"optimizer").mkdir()
    initial = dict(weights=np.zeros(2, np.float32))
    for t in audit.TICKS:
        w = np.full(2, t, np.float32)
        np.save(tmp_path/f"weights/{t}.npy", w)
        marker = dict(tick=t, sha256=audit.digest(w))
        (tmp_path/f"state_{t}.json").write_text(json.dumps(marker))

    def snapshot(t, weight):
        vector = np.full(2, weight, np.float32)
        np.savez(tmp_path/f"optimizer/{t}.npz", weights=vector, m=vector, v=vector, steps=np.int64(100000+t))

    for t in audit.OPTIMIZER:
        snapshot(t, t)
    audit.checkpoints(tmp_path, initial)
    with pytest.raises(ValueError, match="Control start"):
        audit.checkpoints(tmp_path, dict(weights=np.ones(2, np.float32)))
    snapshot(50000, 49999)
    with pytest.raises(ValueError, match="Adam"):
        audit.checkpoints(tmp_path, initial)
    (tmp_path/"teacher").mkdir()
    with pytest.raises(ValueError, match="Extra training"):
        audit.checkpoints(tmp_path, initial)
