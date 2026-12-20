"""Task 00224. A single pixel of one square can enter its neighbor's center tile."""
import numpy as np

from coop_conflicts import conflicts


def test_touching_neighbor_tile_in_both_directions():
    # Centers stay in distinct tiles. The 7 x 7 extent reaches across the
    # x=16 boundary only for x=13 on the left or x=18 on the right.
    xy = np.array([[[a, 8], [b, 8], [40, 40]]
                   for a, b in ((12, 19), (13, 20), (11, 18), (10, 23))])
    for centers in (xy, xy[..., ::-1]):
        tile = centers[..., 0]//16 + 4*(centers[..., 1]//16)
        mixed = conflicts(centers, tile)
        np.testing.assert_array_equal(mixed[:, 0], [False, True, True, False])
        assert not mixed[:, 1:].any()
