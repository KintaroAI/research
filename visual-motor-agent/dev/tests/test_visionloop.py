"""Task 00453. Feedback fidelity, exact recurrence, pixel drift and reading checks."""
import numpy as np
import torch

import boardvision_scores as ref
import cursorblock_world as board
import square_world as squares
import visionloop as v


def scene():
    starts = np.array([[0, 0, 3], [3, 9, -1], [32, 18, 12]], np.int16)
    actions = np.array([b"?", b"R", b"L"])
    lights = squares.lights(3, 123)
    images = np.stack([squares.signal(c, g, a.decode(), lights[i]) if b < 0 else
                       board.signal(c, g, b, a.decode(), lights[i])
                       for i, ((c, g, b), a) in enumerate(zip(starts, actions))])
    return starts, actions, images


def readout(starts, actions, images):
    ids = torch.tensor([-1 if a == b"?" else squares.COMMANDS.index(a.decode()) for a in actions])
    return v.Readout(torch.from_numpy(images), torch.from_numpy(starts), ids)


def test_reference_and_noise():
    starts, actions, images = scene()
    metric = readout(starts, actions, images)
    rng = np.random.default_rng(1101)
    partial = images.copy()
    partial[0, 0, 17:24, 9:16] = 37
    partial[0, :, 4:12, 8:16] = 255
    partial[1, :, 4:12, 8:56] = 48
    partial[2, 2, 33:40, 9:16] = 37
    for x in (images, partial, rng.integers(256, size=images.shape, dtype=np.uint8)):
        expected = ref.measure(x, images, starts, actions)
        original, predicted = torch.from_numpy(images), torch.from_numpy(x)
        result = metric.measure(predicted, original, predicted)
        row = dict(zip(v.COUNTS+v.FLAGS+v.ERRORS, result.numpy().T, strict=True))
        for k in v.COUNTS+v.FLAGS[:-1]+v.ERRORS[:2]:
            np.testing.assert_array_equal(row[k], expected[k])
        np.testing.assert_array_equal(row["change"], expected["pixel_error"])
        np.testing.assert_array_equal(row["board_change"], expected["board_error"])
        np.testing.assert_array_equal(row["two_cycle"], expected["pixel_error"] > 0)


class Invert:
    @staticmethod
    def codes(x):
        return x.float()/255

    @staticmethod
    def paint(x):
        return 1-x


def test_cycles_start_at_two_and_preserve_individual_frames():
    starts, actions, images = scene()
    original = torch.from_numpy(images)
    before = original.clone()
    frames, log = v.loop(Invert(), original, readout(starts, actions, images), (1, 2, 5, 10), False)
    torch.testing.assert_close(before, original)
    assert not log["two_cycle"][0].any() and log["two_cycle"][1:].all()
    for i, x in frames.items():
        np.testing.assert_array_equal(x, 255-images if i%2 else images, strict=True)
    assert (log["exact_frames"][1::2] == 4).all()


def test_quantized_fixed_point():
    class RoundTrip(Invert):
        @staticmethod
        def paint(x):
            return x+.4/255

    starts, actions, images = scene()
    frames, log = v.loop(RoundTrip(), torch.from_numpy(images), readout(starts, actions, images),
                         (1, 3, 7), False)
    assert not log["two_cycle"].any() and not log["change"].any()
    np.testing.assert_array_equal(frames[7], images, strict=True)
    assert all(a.shape == (7, 3) for a in log.values())
    assert all(log[k].dtype == np.bool_ for k in v.FLAGS)


def test_confusion_matrix_counts_changed_and_mixed_block_separately():
    from visionloop_objects import classify, diagnose

    _, _, images = scene()
    truth = classify(images)
    altered = truth.copy()
    altered[0, :, 3] = 1
    altered[1, :, 9] = 0
    altered[2, 0, 12] = 0
    altered[2, 3, 32] = 2
    result = diagnose(truth, altered)
    assert result["unchanged_boards"] == 0
    assert result["obstacles"]["cursor"] == 1
    assert result["obstacles"]["mixed"] == 1
    assert result["only_obstacle_wrong"] == result["failed_no_block"] == 1
    assert result["frame_tile_counts"][4][1] == 4
