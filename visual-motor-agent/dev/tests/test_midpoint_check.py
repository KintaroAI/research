"""Challenge the separate midpoint audit with bad readouts and unusual display phases."""
import numpy as np
import pytest

import midpoint_check as check


def test_observation_may_be_too_short_to_estimate_duration():
    h, _ = check.board_clips("D", 9)
    period, age, copies = check.timing(h[::128])
    assert period.tolist() == [9]*5 + [0]*4
    assert age.tolist() == [0, 1, 2, 3, 4, 0, 0, 0, 0]
    assert copies.tolist() == [3, 2, 1, 0, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError):
        check.timing(h[:, :-1])


def test_center_selection_clamps_and_uses_later_middle():
    period = np.array([7, 7, 6, 5, 0])
    age = np.array([0, 0, 4, 4, 0])
    copies = np.array([0, 3, 0, 0, 0])
    # 8 is the observation, 0..7 are offsets in the model's own output.
    deadlines = check.deadlines(period, age, copies, True)
    assert deadlines[0].tolist() == [8]*6 + [7, 7]
    assert deadlines[1].tolist() == [8]*6 + [6, 6]
    assert deadlines[2].tolist() == [8] + [4]*6 + [7]
    assert deadlines[3].tolist() == [2]*5 + [7]*3
    assert deadlines[4].tolist() == list(range(8))
    assert check.deadlines(period, age, copies, False)[1].tolist() == [8]*3 + list(range(5))


def test_virtual_horizons_must_match_the_shifted_raw_window():
    h, _ = check.board_clips("A", 7)
    # A raw output encodes its horizon, so copying the last available
    # unadjusted prediction when the true source is later is observable.
    raw = np.broadcast_to(np.arange(8, dtype=np.uint8)[None, None, :, None], (len(h), 2, 8, 16))
    labels = check.IDS[h[:, -1, None, None, :]]
    guesses = np.stack([raw]*4)
    for age in range(7):
        rows = slice(age*128, (age+1)*128)
        shift = max(3-age, 0)
        guesses[1, rows, :, :shift] = labels[rows]
        guesses[1, rows, :, shift:] = raw[rows, :, :8-shift]
        for arm in (2, 3):
            k = shift if arm == 3 else 0
            for t in range(1, 9):
                turn = (age+t)//7
                if turn:
                    guesses[arm, rows, :, t-1] = min(7, 7*turn+2-age-k)
                else:
                    guesses[arm, rows, :, t-1:t] = labels[rows]
    clocks = check.timing(h)
    check.all_letters(h, guesses, clocks)
    guesses[3, 0, 1, 6, 3] = guesses[1, 0, 1, 7, 3]
    with pytest.raises(AssertionError):
        check.all_letters(h, guesses, clocks)


def test_plus_seven_has_zero_one_or_two_changes():
    for d in (5, 7, 9):
        ta, td = (check.board_clips(rule, d)[1][:, 6] for rule in "AD")
        mask = (ta != td).reshape(d, -1).sum(1)
        assert mask[0] == (0 if d == 9 else 1907)
        assert mask.tolist().count(1907) == {5: 3, 7: 7, 9: 7}[d]
        if d == 5:
            assert mask[3] == mask[4] and mask[3] != 1907


def test_continuous_draw_opens_with_D_and_never_sees_current_action():
    clips, targets = check.continuous([1, 0, 1], 2)
    changed, alt = check.continuous([1, 1, 1], 2)
    clips = clips.reshape(7, 3, 24, 16)
    np.testing.assert_array_equal(clips[:, 0], check.cross.letters("D")[0][:, 2])
    np.testing.assert_array_equal(clips[:, :2], changed.reshape(clips.shape)[:, :2])
    np.testing.assert_array_equal(clips[:, 1:, :-7], clips[:, :-1, 7:])
    assert (targets[1] != alt[1]).any()


def test_transfer_uses_raw_at_both_new_durations_and_requires_familiar_success():
    def row(first, mean, held, changes):
        return {"7": dict(joint=dict(by_age=[first]+[1800]*6), mean=mean),
                "5": dict(joint=dict(correct=500, total=1000), mean=held),
                "9": dict(joint=dict(correct=500, total=1000), mean=held),
                "Discs": dict(food=dict(hits=1000)), "Stream": dict(misses=changes)}
    rows = [row(0, 70, 60, 100), row(100, 70, 62, 100), row(573, 71, 65, 99),
            row(673, 71, 65, 99)]
    known, transfer = check.decisions(rows)
    assert known == transfer == {"Middle": True, "Combined": True}
    rows[2]["9"]["joint"]["correct"] = 489
    rows[3]["7"]["joint"]["by_age"][0] -= 1
    known, transfer = check.decisions(rows)
    assert known == {"Middle": True, "Combined": False}
    assert not any(transfer.values())
