"""Task 00468. Verify boundary cases in the continuation audit."""
import numpy as np
import pytest
import torch

import pair_stream
import paired_train
import wallpair_audit as audit


def stationary(n):
    state = np.tile(np.array([0, 8, 1 << 1], np.int64), (n, 1))
    return dict(before=state, after=state.copy(), actions=np.full(n, 3, np.int8),
                explore=np.ones(n, bool), hit=np.zeros(n, bool), lights=audit.check.lights(n, 68))


def test_edges_do_not_count_as_walls_and_repeats_need_same_direction():
    data = stationary(6)
    data["actions"][:] = [3, 3, 0, 4, 3, 2]
    data["forced"] = np.array([True, False, False, False, True, False])
    assert audit.collisions(data["before"])[0].tolist() == [False, False, False, True]
    result = audit.exposure(data)
    assert result["wall"] == 3 and result["repeated"] == 1 and result["random_wall"] == 1
    assert result["edge"] == 2 and result["miss"] == 1
    data["forced"][2] = True
    with pytest.raises(ValueError, match="Forced"):
        audit.exposure(data)


def test_old_tail_and_first_additional_command_form_a_single_window():
    old = stationary(17)
    old["hit"][0] = True
    new = stationary(2)
    new["actions"][0] = 4
    full = audit.joined(old, new)
    film = np.concatenate((pair_stream.render(old)[2:], pair_stream.render(new)))
    for i in (0, 1):
        np.testing.assert_array_equal(audit.window(full, i), film[2*i:2*i+33])
    new["before"][0, 0] = 6
    with pytest.raises(ValueError, match="continuing"):
        audit.joined(old, new)


def test_masks_cut_before_the_exploration_but_keep_its_result():
    data = stationary(21)
    data["explore"][:] = False
    data["explore"][13] = True
    data["hit"][15] = True
    valid = paired_train.valid_targets(data["explore"], data["hit"])
    audit.labels(data, valid)
    assert valid.sum(2).tolist() == [[2, 1], [0, 4], [3, 2], [1, 0], [8, 8]]
    valid[1, 1, 0] = False
    with pytest.raises(ValueError, match="target masks"):
        audit.labels(data, valid)


def test_wall_attempts_get_direct_outcome_labels_even_when_repeated():
    data = stationary(21)
    valid = audit.masks(data["explore"], data["hit"])
    assert audit.labels(data, valid) == dict(first=[0, 5], frames=[0, 5], codes=[0, 0])
    data["hit"][14] = True
    with pytest.raises(ValueError, match="Explored"):
        audit.masks(data["explore"], data["hit"])


def test_valid_prefix_losses_match_masked_objective_without_reading_invalid_codes():
    class Codec:
        @staticmethod
        def codes(x):
            return x.reshape(len(x), -1, 4, 64, 64).float()/255

        @staticmethod
        def paint(y):
            return y.flatten(1, 2)

    class Predictor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

        def ahead_block(self, past):
            return past[:, -2:]*self.bias

    codec = Codec()
    pixels = np.random.default_rng(14).integers(256, size=(33, 64, 64), dtype=np.uint8)
    clips = torch.tensor(np.stack((pixels[:-1], pixels[1:])))
    history = codec.codes(clips[:, :24])
    prediction = history[:, -1:] + history[:, -2:]*.25
    for lengths in ((0, 1), (3, 4), (8, 7)):
        valid = np.arange(8) < np.array(lengths)[:, None]
        expected = paired_train.objective(prediction, clips[:, 24:], torch.from_numpy(valid), codec)
        value = audit.loss(codec, Predictor(), np.array([.25], np.float32), pixels, valid)
        np.testing.assert_allclose(value, np.array(expected), atol=1e-6)
