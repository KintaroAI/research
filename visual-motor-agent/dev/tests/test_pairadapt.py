"""Check timing, sampling and exclusions on real paired training examples."""
import numpy as np
import pytest

import eight
import mazecursor as maze
import pair_stream
import pairadapt
from mazecursor_eval import decode


def test_two_distinct_frames_and_exclusions():
    data = pair_stream.generate(200, 46601, .4)
    _, held = maze.held_layouts()
    assert set(data['before'][:, 2]).isdisjoint(held)
    film = pair_stream.render(data)
    np.testing.assert_array_equal(decode(film)[0::2], data['before'])
    np.testing.assert_array_equal(decode(film)[1::2], data['after'])
    np.testing.assert_array_equal(film[0::2, :16], film[1::2, :16])
    np.testing.assert_array_equal(film[1:-1:2, 16:], film[2::2, 16:])
    np.testing.assert_array_equal(eight.actions(film), np.repeat(data['actions'], 2))
    assert data['hit'].any() and (data['explore'] & (data['actions'] == 4)).any()
    assert not (data['hit'] & data['explore']).any()
    data['before'][3, 1] = -1
    with pytest.raises(ValueError):
        pair_stream.render(data)


def test_sampling_both_offsets_at_each_step():
    p = pairadapt.plan()
    idx = p["index"]
    assert idx.shape == (20000, 48)
    assert idx.min() == 0 and idx.max()+3 < 2*pairadapt.MOVES
    assert (idx[:, :24] % 2 == 0).all() and (idx[:, 24:] % 2 == 1).all()
    assert p['sigma'].shape == idx.shape
    assert np.array_equal(np.unique(p['sigma']), np.arange(26))
