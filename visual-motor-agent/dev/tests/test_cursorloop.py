"""Action selection never sees future outcomes, a goal label or a teacher command."""
import numpy as np
import torch

import cursorloop_train as experiment
import square_world


def patches():
    levels = np.zeros((4, 5, 8, 8), np.float32)
    for i, c in enumerate("RCLDU"):
        levels[:, "UDLRC".index(c)] = 1-i/10
    return levels


def test_per_board_memory_exhaustion_and_reset():
    board = square_world.draw(5, 1)
    other = square_world.draw(4, 1)
    memory = experiment.Memory()
    assert not memory.repeated(board)
    assert memory.select(board, "R", patches(), True) == "R"
    assert memory.repeated(board.copy()) and not memory.repeated(other)
    assert memory.select(other, "R", patches(), True) == "R"
    assert "".join(memory.select(board, "R", patches(), True) for _ in range(5)) == "CLDUR"
    assert memory.select(board, "R", patches(), False) == "R"
    assert experiment.Memory().select(board, "R", patches(), True) == "R"


def test_no_op_and_cycle_gate_only_after_the_result():
    memory = experiment.Memory()
    a = square_world.draw(0, 1)
    b = square_world.draw(6, 1)
    assert memory.select(a, "D", patches(), True) == "D"
    assert not memory.repeated(b)
    assert memory.select(b, "U", patches(), True) == "U"
    assert memory.repeated(a)
    assert memory.select(a, "D", patches(), True) == "R"
    assert not experiment.learn("Rest", 50001, True)
    assert experiment.learn("Rest", 50001, False)
    assert experiment.learn("Try", 50001, True)
    assert not experiment.learn("Both", 50001, True)


def test_proposal_and_fallback_ties():
    m = experiment.Memory()
    b = square_world.draw(0, 1)
    ties = np.zeros((4, 5, 8, 8), np.float32)
    assert m.select(b, "?", ties, True) == "?"
    assert m.select(b, "R", patches(), True) == "R"
    ties[:, 3] = 1
    assert m.select(b, "R", ties, True) == "U"


def test_omitted_update_timing():
    ticks = (54273, 54274, 54275)
    for arm, expected in (("Normal", (True, True, True)), ("Hold", (True, False, False)),
                          ("Skip", (True, False, True)), ("Escape", (False, False, False))):
        assert tuple(experiment.learn(arm, t, True) for t in ticks) == expected


def test_mask_omits_only_command_pixels_and_retains_the_divisor():
    y = torch.ones((1, 8, 64, 64), requires_grad=True)
    target = torch.zeros_like(y)
    direct, board = experiment.pixel_mse(y, target, True)
    assert direct.item() == 1 - 1280/32768
    assert board.item() == 1 and experiment.pixel_mse(y, target, False)[0].item() == 1
    direct.backward()
    expected = torch.full_like(y, 2/32768)
    for x in range(8, 49, 10):
        expected[:, :4, 4:12, x:x+8] = 0
    torch.testing.assert_close(expected, y.grad, rtol=0, atol=0)
