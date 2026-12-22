"""Check the sixth rule, its matched open observations and disjoint training pages."""
import numpy as np
import pytest

import nearby_inputs as F


def test_switches_three_successors_without_mutating_d():
    d = np.random.default_rng(255).permutation(16)
    np.testing.assert_array_equal(F.cross_data.CYCLE, d)
    cycle = d.copy()
    cycle[[0, 1]] = cycle[[1, 0]]
    np.testing.assert_array_equal(F.CYCLE, cycle)
    different = F.substitute(d, 1) != F.cross_data.substitute(d, 1)
    assert sorted(d[different]) == [2, 7, 12]
    for turns in (-17, -2, -1, 0, 1, 2, 16, 35):
        np.testing.assert_array_equal(F.substitute(cycle, turns), np.roll(cycle, -turns))


def test_matched_final_page_and_independent_past_and_future():
    ref, new = F.cross_data.exam("D"), F.exam()
    np.testing.assert_array_equal(new["recordings"], ref["recordings"], strict=True)
    np.testing.assert_array_equal(new["history"][:, :, -1], ref["history"][:, :, -1], strict=True)
    full = np.concatenate([new["history"], new["future"]], axis=2)
    assert full.shape == (7, 128, 32, 16) and full.dtype == np.uint8
    mapping = np.empty(16, np.uint8)
    mapping[F.CYCLE] = np.roll(F.CYCLE, -1)
    for age in range(7):
        for i in range(1, 32):
            prior = full[age, :, i-1]
            expected = mapping[prior] if (i-23+age) % 7 == 0 else prior
            np.testing.assert_array_equal(full[age, :, i], expected)
    conflict = new["future"][:, :, 6] != ref["future"][:, :, 6]
    np.testing.assert_array_equal(conflict, np.isin(full[:, :, 23], [2, 7, 12]))
    assert conflict.sum() == 2688
    assert not np.any(np.all(new["history"] == new["future"][:, :, 6:7], axis=-1))


def test_rejects_an_open_page_even_at_another_f_phase():
    open_page = F.exam()["history"][0, :1, -1]
    with pytest.raises(ValueError, match="Repeated board orbit"):
        F.pages(F.substitute(open_page, 5))


def test_complete_disjoint_orbits_return_to_initial_board():
    first = F.boards(F.SEED, F.BLOCKS)
    pages = F.pages(first)
    assert F.SAVES[-1] == F.LENGTH == 48000
    assert pages.shape == (96, 16, 16)
    assert len({bytes(row) for row in pages.reshape(-1, 16)}) == 1536
    np.testing.assert_array_equal(pages[:, 0], first, strict=True)
    np.testing.assert_array_equal(F.substitute(pages, 1), np.roll(pages, -1, axis=1))
