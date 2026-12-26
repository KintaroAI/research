"""Only internal obstructions and legal moves contribute."""
import numpy as np
from wallpair_distinguish import distinguish


def test_diagonal_pairs_ignore_edges_and_any_same_board_shortcut():
    # At 7 the open directions are up and left. At 0 all directions are open or out of bounds.
    start = np.array([[7, 35, (1 << 8) | (1 << 13)], [0, 35, 0]])
    guess = np.repeat(start[:, None, :], 4, axis=1)
    assert distinguish(start, guess) == dict(pairs=4, both=0, starts=1, any_pair=0, all=0, copied_on_open=4)
    guess[0, 0, 0] = 1
    assert distinguish(start, guess) == dict(pairs=4, both=2, starts=1, any_pair=1, all=0, copied_on_open=3)
    guess[0, 2, 0] = 6
    assert distinguish(start, guess) == dict(pairs=4, both=4, starts=1, any_pair=1, all=1, copied_on_open=2)
    guess[0, 0, 1] = 34
    assert distinguish(start, guess)['both'] == 2
