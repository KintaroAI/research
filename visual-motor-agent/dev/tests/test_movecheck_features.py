"""Task 00427. Synthetic CPU checks of frozen feature reconstruction."""
import hashlib

import numpy as np
import pytest
import torch

from latent_wm import Model
import movecheck
import movecheck_features as check
from printed_train import MODEL
import square_world


def test_selection_and_schedules():
    assert check.SCHEDULE == movecheck.SCHEDULE
    assert sum(map(len, check.SCHEDULE.values())) == 61
    assert check.PARENT == movecheck.SOURCE
    pairs, labels = check.design(*check.cursor.trials())
    assert hashlib.sha256(pairs).hexdigest() == (
        "04b3a4b94ad9ca576c59f556c9d66c5b085cdf04c5178c10f89a53e7909918e2")
    assert hashlib.sha256(labels).hexdigest() == (
        "67471cfa07adb3b24850edaac45c044538c7aefcdb7304c54ee08fe6356c7ded")
    reference, actions = movecheck.layouts()
    check.exact(pairs, reference, "pairs")
    check.exact(labels, actions, "labels")
    check.exact(check.square_check.render(), square_world.boards(), "unmarked frames")


def test_reject_repeated_or_exposed_boards(tmp_path):
    starts, legal = check.cursor.trials()
    bad = starts.copy()
    bad[0] = starts[1]
    with pytest.raises(ValueError, match="Repeated"):
        check.design(bad, legal)
    pairs, labels = check.design(starts, legal)
    assert np.all(np.diff(labels[180:].astype(int)) >= 0)
    np.savez(tmp_path/"boards.npz", pairs=pairs, labels=labels)

    def inputs(rows):
        path = tmp_path/"demos.npz"
        np.savez(path, **{"teach": rows, "return": pairs[180:200]})
        files = {"demos.npz": hashlib.sha256(path.read_bytes()).hexdigest()}
        return check.inputs(tmp_path, tmp_path, files)

    with pytest.raises(ValueError, match="Withheld"):
        inputs(pairs[179:])
    with pytest.raises(ValueError, match="Unfamiliar"):
        inputs(pairs[181:])
    recovered, frames, visits = inputs(pairs[180:])
    assert np.array_equal(recovered, starts)
    check.exact(frames, square_world.boards()[tuple(pairs.T)], "images")
    assert visits == [dict(exposed=228, minimum=1), dict(exposed=20, minimum=0)]
    np.savez(tmp_path/"boards.npz", pairs=pairs, labels=np.roll(labels, 1))
    with pytest.raises(ValueError, match="labels"):
        inputs(pairs[180:])


@torch.inference_mode()
def test_rebuilt_features_match_hooks_on_frozen_synthetic_network(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(427).get_state())
        codec = Model(MODEL).eval().requires_grad_(False)
        net = codec.predictor
        # At initialization the zero output head would mask wrong token order in the decoder.
        net.out.weight.normal_(std=.09)
        net.out.bias.normal_(std=.1)
        z = torch.randn(3, 6, 64, 4, 4)
    flat = torch.nn.utils.parameters_to_vector(net.parameters())
    weights = check.unpack(flat)
    with pytest.raises(ValueError, match="predictor"):
        check.unpack(flat[1:])
    with pytest.raises(ValueError, match="six"):
        check.predict(weights, z[:, :-1])
    _, forecast = check.predict(weights, z)
    assert torch.equal(forecast, z[:, -1:]+net.ahead_block(z))
    boards = check.square_check.render()[[0, 27, 35], [1, 5, 30]]
    history = torch.from_numpy(boards).unsqueeze(1).repeat(1, 24, 1, 1)
    arrays = movecheck.capture(codec, net, history)
    result, examples = check.extract(codec, weights, boards)
    assert set(result) == {*movecheck.STAGES, "squares", "native"}
    path = tmp_path/"small.npz"
    np.savez(path, **arrays)
    check.compare(path, result)
    z = codec.codes(history)
    frames = (255*codec.paint(z[:, -1:]+net.ahead_block(z))).round().byte().numpy()
    check.exact(examples, frames[:2], "examples")
    arrays["L6"][1, 10] += np.float32(.0001)
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="L6"):
        check.compare(path, result)
    del arrays["Norm"]
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="fields"):
        check.compare(path, result)


def test_native_patches_tie_means_and_reference_corruption(tmp_path):
    frames = np.zeros((7, 8, 64, 64), np.uint8)
    frames[:, 4:] = 255
    for i in range(5):
        frames[i, i % 4, 11, 15+i*10] = 1
    frames[6, 1, 9, [10, 30]] = 255
    result = check.commands(frames)
    assert result["native"].tolist() == [0, 1, 2, 3, 4, 5, 5]
    assert np.array_equal(result["pixels"][:5], np.eye(5)/256)
    check.exact(result["squares"], square_world.extract(frames), "squares")
    starts = np.arange(21, dtype=np.int16).reshape(7, 3)
    archived = dict(starts=starts, squares=result["squares"][:, None].copy(),
                    actions=check.CODES[result["native"]][:, None], forecasts=frames[:2, None],
                    examples=np.arange(2, dtype=np.int16))
    path = tmp_path/"archive.npz"
    np.savez(path, **archived)
    check.original(path, starts, result, frames[:2])
    archived["actions"][1, 0] = b"C"
    np.savez(path, **archived)
    with pytest.raises(ValueError, match="actions"):
        check.original(path, starts, result, frames[:2])
    archived["squares"][0, 0, 0, 0, 7, 7] = 2
    np.savez(path, **archived)
    with pytest.raises(ValueError, match="square pixels"):
        check.original(path, starts, result, frames[:2])
