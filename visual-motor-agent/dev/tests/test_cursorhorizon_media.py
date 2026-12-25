"""Byte-accurate comparisons in the imagined rollout viewer."""
import numpy as np
import pytest

from cursorhorizon_media import difference


def test_difference_is_symmetric_and_clips_without_wraparound():
    a = np.zeros((64, 64), np.uint8)
    b = np.zeros_like(a)
    a[1, :4] = [10, 0, 91, 255]
    b[1, :4] = [10, 63, 27, 0]
    result = difference(a, b)
    assert result.dtype == np.uint8
    assert result[1, :4].tolist() == [0, 252, 255, 255]
    np.testing.assert_array_equal(difference(b, a), result)


def test_reject_wrong_scale():
    image = np.zeros((64, 64), np.uint8)
    with pytest.raises(ValueError, match="byte images"):
        difference(image/255, image)


def test_horizon_excludes_success_and_can_recover_only_current_accuracy():
    from cursorhorizon_media import count

    rows = np.array([b"clear", b"clear", b"empty"])
    valid = np.array([[1, 0, 0], [1, 1, 1], [1, 1, 1]], bool)
    correct = valid.copy()
    correct[1, 1] = False
    prefix = np.logical_and.accumulate(correct, axis=1)
    totals = count("clear", rows, valid, correct, prefix)
    assert totals.tolist() == [[2, 2, 2], [1, 0, 0], [1, 1, 0]]
    with pytest.raises(ValueError, match="inconsistent|Inconsistent"):
        count("clear", rows, valid, correct, correct)


def test_mean_image_uses_all_four_predictions():
    from cursorhorizon_media import mean_image

    frames = np.full((4, 64, 64), 200, np.uint8)
    frames[0] = 100
    assert (mean_image(frames) == 175).all()


def test_horizon_is_consecutive_and_includes_equality():
    from cursorhorizon_media import horizon

    assert horizon([(30, 27, 27), (30, 30, 26), (30, 30, 30)]) == 1
    assert horizon([(29, 29, 29)]) == 0
    assert horizon([(100, 100, 100), (90, 86, 81)]) == 2


def test_calibration_changes_only_board_readout():
    from cursorhorizon_media import evaluate

    actual = np.array([[[0, 2, -1], [1, 2, -1], [2, 2, -1], [2, 2, -1]]])
    data = dict(actual=actual, decoded=np.zeros((1, 3, 3)), calibrated=actual[:, 1:],
                actions=np.array([[b"R", b"?", b"C"]]), valid=np.array([[True, True, False]]))
    assert not evaluate(data, "decoded")["correct"].any()
    result = evaluate(data, "calibrated")
    assert result["correct"].tolist() == [[True, False, False]]
    assert result["valid"] is data["valid"]
