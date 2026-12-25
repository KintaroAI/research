import numpy as np
import pytest

from cmdtexture import N, SAVES
from passdepth_report import curve


@pytest.mark.parametrize("off", [True, False])
def test_separate_and_joint_failures(off):
    flags = np.zeros((1000, N), bool)
    trace = dict(exact_frames=np.full(flags.shape, 4, np.uint8), command_correct=~flags,
                 false_positive=flags.copy(), lit_below_threshold=flags.copy())
    # Two command errors, one on a clip that also suffers a transient board error.
    trace["exact_frames"][200, :2] = 3
    trace["false_positive" if off else "lit_below_threshold"][300, 1:3] = True
    summary = {str(t): {"history": {field: dict(endpoint=N, uninterrupted=N-2*(t > 301))
                                    for field in ("board", "strict_command")}} for t in SAVES}
    result = curve(trace, off, summary)
    np.testing.assert_array_equal(result[-1], [N, N-2, N, N-2, N, N-3])
    np.testing.assert_array_equal(result[300], [N, N-2, N-2, N-2, N-2, N-3])


def test_learning_curve_averages_only_board_and_keeps_failures():
    from passdepth_progress import rows

    board = np.full((10, N), 4, np.uint8)
    commands = np.ones_like(board, bool)
    dim = np.zeros_like(board, bool)
    board[0, 0] = 3
    commands[1, 1] = False
    dim[2, 2] = True
    records = dict(exact_frames=board, command_correct=commands, lit_below_threshold=dim,
                   board_error=np.full(board.shape, 4*48*48))
    assert list(rows(records)) == [[1, N-1, N, N-1, 1.], [2, N, N-1, N-2, 1.],
                                   [5, N, N, N-3, 1.], [10, N, N, N-3, 1.]]
