"""Task 481. Intervention, masking and handover invariants."""
import numpy as np
import pytest

import randommoves_verify as audit


def test_fixed_schedule_and_cpu_samples():
    forced = audit.schedule()
    assert np.all(forced[:12000] == -1)
    assert np.all((forced[12000:].reshape(4, -1) >= 0).sum(1) == 600)
    np.testing.assert_array_equal(np.bincount(forced[forced >= 0]), [599, 600, 578, 623])
    # Even if a boundary follows every command, the six archived checkpoints
    # all have at least the first command supervised on their following update.
    ticks = np.array([12000, 12500, 24000, 36000, 48000, 59500])
    assert audit.labels(forced, np.ones(len(forced), bool))[ticks-12000, 0, 0].all()


def test_forced_action_overrules_even_a_proposed_click():
    pixels = np.zeros((3, 64, 64), np.uint8)
    pixels[0, 4, 48] = 41
    pixels[1, 4, 18] = 134
    forced = np.array([2, 1, -1], np.int8)
    proposed = np.array([4, 1, 0], np.int8)
    data = dict(actions=np.array([2, 1, 0], np.int8), policy=pixels)
    audit.choices(data, proposed, forced)
    with pytest.raises(ValueError, match="Original proposal"):
        audit.choices(data, data["actions"], forced)
    data["actions"][0] = 4
    with pytest.raises(ValueError, match="Imposed"):
        audit.choices(data, proposed, forced)


def test_command_always_masked_and_real_result_seen_once():
    forced = np.full(35, -1, np.int8)
    forced[[20, 21, 22, 34]] = [0, 0, 3, 1]
    reset = np.arange(35) == 22
    valid = audit.labels(forced, reset, begin=20)
    # The first new command ends the second query's supervised prefix.
    np.testing.assert_array_equal(valid[0].sum(-1), [8, 7])
    counts = audit.exposure(forced, reset, valid, begin=20)
    assert not counts[forced >= 0, 0].any()
    np.testing.assert_array_equal(counts[forced >= 0, 1], [1, 1, 0, 0])
    valid[0, 1, -1] = True
    with pytest.raises(ValueError, match="Imitated"):
        audit.exposure(forced, reset, valid, begin=20)


def test_agreement_only_when_forced_and_timeout_same_step():
    forced = np.full(21, -1, np.int8)
    forced[16] = 2
    reset = np.arange(21) == 16
    valid = audit.labels(forced, reset, begin=16)
    assert not valid[-1].any()
    losses = np.zeros((len(valid), 2), np.float32)
    assert audit.check_losses(valid, losses) == 1
    losses[-1, 1] = .5
    with pytest.raises(ValueError, match="without a target"):
        audit.check_losses(valid, losses)
    losses[-1] = 0
    losses[-2] = [1, .01]
    with pytest.raises(ValueError, match="Partial"):
        audit.check_losses(valid, losses)


def test_period_sums_keep_boundary_flags():
    blocks = [dict(start=i*1000+1, stop=(i+1)*1000, commands=[i, 0, 0, 0, 1000-i],
                   repeated=int(i == 12)) for i in range(24)]
    first, last = audit.periods(blocks)
    assert first["commands"] == [66, 0, 0, 0, 11934] and first["repeated"] == 0
    assert last["start"] == 12001 and last["stop"] == 24000 and last["repeated"] == 1
