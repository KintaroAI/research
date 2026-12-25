"""Task 00444. Independent counterexamples for the teacher audit."""
import numpy as np
import pytest
import torch

import cursorteach_verify as audit


def sample(arm):
    # The first click misses, the second succeeds and the third renews
    # the penalty window. The last click succeeds on the final update.
    actions = np.frombuffer(b"CRCRCLCCLC", "S1").copy()
    cursors = np.array([0, 0, 1, 1, 2, 2, 1, 1, 1, 0])
    targets = np.array([1, 1, 1, 2, 2, 0, 0, 0, 0, 0, 4])
    before = np.column_stack((cursors, targets[:-1], np.full(len(actions), 35)))
    after = before.copy()
    after[:, 1] = targets[1:]
    penalties = np.ones(len(actions), np.float32)
    if arm == "Reward":
        penalties[2:8] = .1
        penalties[-1] = .1
    losses = np.arange(20, dtype=np.float32).reshape(-1, 2)/32
    losses[0] = 0
    return dict(before=before, after=after, actions=actions, penalty=penalties, teacher_loss=losses)


@pytest.mark.parametrize("arm", audit.ARMS)
def test_renewed_window_includes_click_and_next_three_moves(arm):
    assert np.flatnonzero(audit.schedule(arm, sample(arm))).tolist() == [2, 4, 9]


@pytest.mark.parametrize("i,value", [(0, .1), (1, .1), (2, 1.), (4, .01), (7, 1.), (8, .1), (9, 1.)])
def test_miss_early_late_stacked_and_missing_penalties(i, value):
    data = sample("Reward")
    data["penalty"][i] = value
    with pytest.raises(ValueError, match="penalty"):
        audit.schedule("Reward", data)


@pytest.mark.parametrize("arm", ["Frozen", "Slow"])
def test_no_renewal_for_unconditional_teachers(arm):
    with pytest.raises(ValueError, match="penalty"):
        audit.schedule(arm, sample("Reward"))


def test_target_change_requires_successful_click():
    data = sample("Slow")
    data["actions"][2] = b"R"
    with pytest.raises(ValueError, match="refresh"):
        audit.schedule("Slow", data)


@pytest.mark.parametrize("i,j,value", [(0, 0, .001), (0, 1, .001), (2, 1, 1.1), (2, 0, -.1), (4, 0, np.nan)])
def test_invalid_disagreement(i, j, value):
    data = sample("Slow")
    data["teacher_loss"][i, j] = value
    with pytest.raises(ValueError):
        audit.schedule("Slow", data)


def test_small_training_vs_inference_roundoff_only():
    data = sample("Frozen")
    data["teacher_loss"][0] = [4.5129259e-16, 3.3195238e-11]
    audit.schedule("Frozen", data)
    for gap in ([2.e-14, 0.], [0., 2.e-10]):
        data["teacher_loss"][0] = gap
        with pytest.raises(ValueError, match="initial disagreement"):
            audit.schedule("Frozen", data)


def test_command_and_teacher_use_inference_but_losses_use_gradient_tracking():
    class Net(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.delta = torch.nn.Parameter(torch.tensor([value]))

        def ahead_block(self, past):
            delta = self.delta + (.25 if torch.is_grad_enabled() else 0.)
            if not self.delta.requires_grad:
                delta = delta + .125
            return torch.ones_like(past[:, :8])*delta

    class Codec:
        codes = paint = staticmethod(lambda x: x.float())

    frames = torch.zeros((1, 32, 64, 64), dtype=torch.uint8)
    patches = np.full((4, 5, 8, 8), .25, np.float32)
    args = Codec(), Net(0.), torch.tensor([.25]), frames, patches
    actual = np.full(3, .5**2, np.float32)
    teacher = Net(.25).requires_grad_(False)
    audit.check_prediction(*args, actual, teacher)
    assert args[1].delta.requires_grad and not teacher.delta.requires_grad
    with pytest.raises(ValueError, match="Wrong initial flags"):
        audit.check_prediction(*args, actual, Net(.25))
    with pytest.raises(ValueError, match="inference latent"):
        audit.check_prediction(*args, actual, Net(.5).requires_grad_(False))
    assert args[1].delta.requires_grad
    with pytest.raises(ValueError, match="training losses"):
        audit.check_prediction(*args, np.full(3, .25**2, np.float32))


def test_first_click_shared_before_different_updates():
    slow = sample("Slow")
    reference = {k: v for k, v in slow.items() if k != "penalty"}
    reward = sample("Reward")
    reward["teacher_loss"][3, 1] += .1
    audit.same_prefix(reward, reference, 3)
    reward["teacher_loss"][2, 0] += .1
    with pytest.raises(ValueError, match="prefix teacher_loss"):
        audit.same_prefix(reward, reference, 3)


@pytest.mark.parametrize("coefficient", [1., .1])
def test_student_gradient_includes_both_detached_teacher_errors(coefficient):
    class Codec:
        def codes(self, frames):
            return frames.float()/255

        def paint(self, latent):
            return latent*.5

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.delta = torch.nn.Parameter(torch.zeros(1))

        def ahead_block(self, past):
            assert past.shape[1] == 24
            return torch.ones_like(past[:, :8])*self.delta

    student, teacher = Net(), Net()
    frames = torch.zeros((1, 32, 2, 2), dtype=torch.uint8)
    frames[:, 24:] = 255
    gap, grad = audit.gradient(Codec(), student, teacher, torch.tensor([.5]), torch.tensor([.25]),
                               frames, coefficient)
    # The observed latent is 1 and observed pixel is 1. The teacher predicts
    # .25 and .125. The pixel decoder has derivative .5.
    expected = 2*(.5-1) + (.25-1) + coefficient*(2*(.5-.25)+(.25-.125))
    np.testing.assert_array_equal(gap, [.25**2, .125**2])
    torch.testing.assert_close(grad, torch.tensor([expected]))
    assert teacher.delta.item() == .25 and teacher.delta.grad is None


@pytest.mark.parametrize("arm", audit.ARMS)
def test_frozen_or_stalled_teacher_and_archive_schedule(tmp_path, monkeypatch, arm):
    folder = tmp_path/arm
    directory = folder/"teacher"
    directory.mkdir(parents=True)
    monkeypatch.setattr(audit, "WIDTH", 2)
    monkeypatch.setattr(audit, "stream", lambda *args: None)
    states = {t: {"weights": "student"} for t in audit.OPTIMIZER}
    monkeypatch.setattr(audit, "snapshots", lambda *args: states)
    initial = {"weights": np.zeros(2, np.float32)}
    for t in audit.SAVES:
        np.save(directory/f"{t}.npy", np.full(2, 0 if arm == "Frozen" else t, np.float32))
    audit.verify(folder, initial, {}, None)
    final = directory/f"{audit.END}.npy"
    np.save(final, np.full(2, 1 if arm == "Frozen" else audit.END-1, np.float32))
    with pytest.raises(ValueError, match="teacher|tracking"):
        audit.verify(folder, initial, {}, None)
    final.unlink()
    with pytest.raises(ValueError, match="schedule"):
        audit.verify(folder, initial, {}, None)
