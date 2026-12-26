"""Command on the old board, then the same light on the result. Tasks 465–466."""
import numpy as np

import mazecursor as maze
from priming_audit import require
import square_world as strip

LIGHT = 46501


def probes():
    """Rebuild 12 complete pairs. The thirteenth earlier board anchors the first command."""
    cases, _ = maze.held_layouts()
    n = len(cases)
    lamps = strip.lights(n*44, LIGHT)[:, 0].reshape(n, 44, 8, 8)
    history = np.empty((n, 24, 64, 64), np.uint8)
    starts = np.empty((n, 3), np.int64)
    teacher = np.empty((n, 8), np.int8)
    future = np.empty((n, 8, 3), np.int64)
    for i, (start, path, past, _) in enumerate(cases):
        starts[i] = start
        require(past[-1] == (start, 4), "Expected click into the held maze")
        for j, ((old, _), (new, a)) in enumerate(zip(past[-13:-1], past[-12:], strict=True)):
            require((a == 4 and old[0] == old[1] == new[0]) or
                    (a != 4 and new == (maze.move(old[0], a, old[2]), *old[1:])), "Broken history")
            history[i, 2*j] = maze.frame(old, a, lamps[i, j])
            history[i, 2*j+1] = maze.frame(new, a, lamps[i, j])
        for j, (state, a) in enumerate(maze.outcomes(start, path[:8])):
            teacher[i, j] = a
            future[i, j] = state
    return dict(history=history, starts=starts, teacher=teacher, future=future, lights=lamps[:, 12:].copy())


def branches(data):
    """Insert U, D, L, R, C separately. Repeat once, then resume shortest play."""
    n = len(data["starts"])
    film = np.empty((n, 5, 9, 64, 64), np.uint8)
    states = np.empty((n, 5, 8, 3), np.int64)
    commands = np.empty((n, 5, 8), np.int8)
    for i, (start, lights) in enumerate(zip(data["starts"], data["lights"], strict=True)):
        for branch in range(5):
            c, g, mask = map(int, start)
            for j in range(5):
                a = branch if j < 2 else maze.teacher(c, g, mask)
                require(c != g, "A reset would invalidate the branch")
                k = 2*j
                film[i, branch, k] = maze.frame((c, g, mask), a, lights[j])
                if k == 8:
                    break
                states[i, branch, k] = c, g, mask
                commands[i, branch, k:k+2] = a
                c = maze.move(c, a, mask)
                states[i, branch, k+1] = c, g, mask
                film[i, branch, k+1] = maze.frame((c, g, mask), a, lights[j])
    return film, states, commands
