"""Task 00457. Check both loss terms, feedback path and the matched comparisons."""
import numpy as np
import pytest
import torch

import twopass_verify as audit


def test_average_loss_requires_both_terms_and_same_gpu_start():
    x = np.array([[.001, .03], [.002, .005], [.004, .004]], np.float32)
    correct = (x[:, 0]+x[:, 1])/2
    audit.losses(x, correct, x[0, 0])
    with pytest.raises(ValueError, match="mean training loss"):
        audit.losses(x, x[:, 0], x[0, 0])
    with pytest.raises(ValueError, match="Initial loss"):
        audit.losses(x, correct, x[0, 1])
    x[2, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid loss"):
        audit.losses(x, correct, x[0, 0])


def test_both_costs_against_same_target_with_integer_feedback():
    class Uniform:
        def __init__(self):
            self.calls = []

        def codes(self, x):
            self.calls.append(x.clone())
            return x

        def paint(self, x):
            return x.double()/255+.7/255

    initial = np.full((2, 4, 5, 5), 20, np.uint8)
    target = np.full_like(initial, 100)
    model = Uniform()
    terms = audit.first_terms(model, initial, target)
    assert len(model.calls) == 2
    assert torch.all(model.calls[0] == 20) and torch.all(model.calls[1] == 21)
    np.testing.assert_allclose(terms, (1+8*100/255)*((np.array([20.7, 21.7])-100)/255)**2)


def test_first_terms_include_horizontal_and_vertical_errors():
    class Stripe:
        def codes(self, x):
            return x

        def paint(self, x):
            return x.float()/255

    raw = np.array([[[[255, 0], [0, 255]]]], np.uint8)
    terms = audit.first_terms(Stripe(), raw, np.zeros_like(raw))
    # Pixel error 1/2, horizontal and vertical error both 1.
    np.testing.assert_allclose(terms, [1.5, 1.5])


def test_failure_audit_distinguishes_recovered_and_mixed_tiles():
    starts = np.array([[0, 1, 2], [4, 5, 6]], np.int16)
    raw = audit.boards.render(starts, np.array([-1, -1]), None)
    data = dict(starts=starts, actions=np.array([b"?", b"?"]), target=raw.copy())
    raw[0, 2, 17:24, 25:32] = 37
    good = np.array([[True, False], [False, True]])
    rows = [dict(layout=1, cursor=0, target=1, obstacles=[2], command="?", first=2, passes_wrong=1,
                 final_changes=[dict(cell=2, original="block", final=["block", "block", "empty", "block"])]),
            dict(layout=2, cursor=4, target=5, obstacles=[6], command="?", first=1, passes_wrong=1,
                 final_changes=[])]
    audit.check_failures(rows, raw, good, data)
    with pytest.raises(ValueError, match="breakdown"):
        audit.check_failures(rows[:1], raw, good, data)


def test_useful_and_matches_filter_distinct_requirements():
    result = dict(gain=40, improved=True, uninterrupted=True, commands=True)
    ordinary = dict(Control=result, Filter=dict(gain=0, uninterrupted=True))
    noisy = dict(Control=result, Filter=dict(gain=-1, uninterrupted=True))
    checks = {"0": ordinary, "25": noisy}
    saved = dict(useful=True, matches_filter=False, conditions=dict.fromkeys(checks, result))
    audit.check_decisions(saved, checks)
    noisy["Filter"]["gain"] = 0
    with pytest.raises(ValueError, match="matches_filter"):
        audit.check_decisions(saved, checks)
    noisy["Filter"]["uninterrupted"] = False
    audit.check_decisions(saved, checks)


def test_second_replay_requires_unmodified_first_pixels():
    class Codec:
        def codes(self, x):
            assert torch.equal(x[:, :, 4, 8], torch.full_like(x[:, :, 4, 8], 255))
            return torch.zeros(len(x), 1, 64, 4, 4)

        def paint(self, code):
            return torch.zeros(len(code), 4, 64, 64)

    first = np.zeros(audit.probe.SHAPE, np.uint8)
    first[:, :, 4, 8] = 255
    raw = np.zeros_like(first)
    t = dict(change=np.full((2, len(first)), 255*4, np.int32),
             board_change=np.zeros((2, len(first)), np.int32), two_cycle=np.ones((2, len(first)), bool))
    checks = []
    audit.check_transitions(raw, first, 2, 1, t, Codec(), checks, raw)
    assert checks == [(0., 0.)]
    with pytest.raises(ValueError, match="change"):
        audit.check_transitions(raw, audit.previous.flattened(first), 2, 1, t, Codec(), checks, raw)
