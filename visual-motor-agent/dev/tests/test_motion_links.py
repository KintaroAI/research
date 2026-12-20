"""Exploratory center link breakdown for task 00223."""
import numpy as np

from motion_links import handoffs


def test_handoff_categories_on_each_side_of_a_boundary():
    # Each target goes from tile 0 to 1. A 7-pixel square centered at x=13
    # reaches column 16, whereas one centered at x=12 ends in column 15.
    tiles = np.tile([[[0], [1]]], (5, 1, 1))
    prev = np.array([13, 13, 12, 12, 13])
    xy = np.stack((prev, prev), axis=-1).reshape(5, 1, 1, 2)
    parent = np.zeros((5, 1, 16), int)
    parent[1:3, 0, 1] = 1
    linked = np.ones_like(parent, bool)
    linked[0, 0, 1] = False
    age = np.zeros((5, 2, 16), int)
    age[4, 1, 1] = 2
    states = handoffs(tiles, parent, linked, age, xy)
    for i, label in enumerate(("no_link", "other_part", "outside", "expired", "inherited")):
        np.testing.assert_array_equal(states[label].ravel(), np.arange(5) == i)
