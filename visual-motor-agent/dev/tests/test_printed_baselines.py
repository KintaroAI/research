"""Synthetic character sequences only. No corpus or held-out targets are needed."""
import numpy as np
import pytest

from printed_baselines import predictions
from world.printed_glyphs import ALPHABET


def ids(text):
    return np.array([ALPHABET.index(c) for c in text], dtype=np.uint8)


def test_default_horizons_and_last_observation():
    contexts = np.stack([ids("!A"), ids("zA"), ids(" A"), ids("AB")])
    result = predictions(ids("ABCA"), contexts)
    assert set(result) == {"frequency", "bigram"}
    for row in result.values():
        assert row.shape == (4, 6) and row.dtype.kind in "iu"
    np.testing.assert_array_equal(result["frequency"], np.tile(ids("AAAAAA"), (4, 1)))
    np.testing.assert_array_equal(result["bigram"], [ids("BCBCBC")]*3 + [ids("CACACA")])


def test_intermediate_uncertainty_is_marginalized():
    # A most often leads to B, which spreads mass across W, Y and Z.
    # A -> C -> X is twice as likely as any individual path through B.
    result = predictions(ids("ABYABZABWACXACX"), [ids("A")], horizons=(2, 1, 3, 2))
    np.testing.assert_array_equal(result["bigram"], [ids("XBAX")])


def test_ties_unseen_rows_and_no_wrap_at_the_split():
    # z -> a,b equally. Terminal b and unseen ! both use the training frequency.
    result = predictions(ids("zazb"), ids("zb!")[:, None], (1,))
    np.testing.assert_array_equal(result["bigram"][:, 0], ids("azz"))
    # A terminal ID cannot point back to the first character across the split.
    result = predictions(ids("abbc"), [ids("c")], (1,))
    np.testing.assert_array_equal(result["bigram"], [ids("b")])
    result = predictions(ids(" \n"), [ids("!")], (1,))
    np.testing.assert_array_equal(result["frequency"], [ids("\n")])
    np.testing.assert_array_equal(result["bigram"], [ids("\n")])
    single = predictions(ids("z"), [ids("a")], (1, 32))
    np.testing.assert_array_equal(single["bigram"], [ids("zz")])


@pytest.mark.parametrize("train, context, horizons", [
    ([], [[0]], [1]), ([[1]], [[0]], [1]), ([1], [0], [1]), ([1], [[]], [1]),
    ([-1], [[0]], [1]), ([0], [[len(ALPHABET)]], [1]), ([0.], [[1]], [1]),
    ([0], [[1]], [0]), ([0], [[1]], [1.5]), ([0], [[1]], []),
])
def test_invalid_inputs(train, context, horizons):
    with pytest.raises(ValueError):
        predictions(train, context, horizons)
