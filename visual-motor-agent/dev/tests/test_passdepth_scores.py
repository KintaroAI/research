"""Task 00458. Synthetic endpoint, command, and paired history checks."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

import passdepth_scores as scores
import square_world


def cases(clean, noisy):
    def final(n, uninterrupted, bright=792):
        return dict(clips=792, exact_clips=n, history=dict(
            board=dict(endpoint=n, uninterrupted=uninterrupted),
            strict_command=dict(uninterrupted=bright)))
    return {"0": {"1000": final(*clean)}, "25": {"1000": final(*noisy)}}


TWICE = cases((756, 756), (753, 753))
FILTER = cases((784, 784), (784, 784))


def test_single_extra_board_is_sufficient_for_strict_improvement():
    result = scores.decide(cases((757, 757), (754, 754)), TWICE, FILTER)
    assert result["numerical"] and result["useful"] and not result["matches_filter"]
    assert result["conditions"]["0"] == dict(gain=1, improved=True, uninterrupted=True, commands=True)


@pytest.mark.parametrize("noisy,gain", [((753, 753), 0), ((752, 751), -1)])
def test_improving_clean_alone_is_insufficient(noisy, gain):
    result = scores.decide(cases((792, 792), noisy), TWICE, FILTER)
    assert result["conditions"]["25"]["gain"] == gain
    assert not result["conditions"]["25"]["improved"]
    assert not result["numerical"] and not result["useful"]


def test_uninterrupted_must_increase_even_when_endpoint_rises():
    result = scores.decide(cases((790, 756), (792, 792)), TWICE, FILTER)
    assert result["numerical"] and not result["useful"] and not result["matches_filter"]
    assert not result["conditions"]["0"]["uninterrupted"]


def test_brightness_loss_is_a_failure_even_at_manual_retention():
    result = scores.decide(cases((784, 784), (784, 784, 791)), TWICE, FILTER)
    assert result["numerical"] and result["matches_filter"] and not result["useful"]
    assert not result["conditions"]["25"]["commands"]


def test_manual_requires_both_measures_at_both_starts():
    result = scores.decide(cases((792, 783), (790, 790)), TWICE, FILTER)
    assert result["useful"] and not result["matches_filter"]
    exact = scores.decide(FILTER, TWICE, FILTER)
    assert exact["useful"] and exact["matches_filter"]


@pytest.mark.parametrize("arm", ["Off", "Uniform", "Speckled"])
def test_feedback_checks_unsaved_pass_failures(monkeypatch, arm):
    target = np.broadcast_to(square_world.draw(34, 35), (2, 4, 64, 64)).copy()
    target[1, :, 17:24, 9:16] = 122
    if arm != "Off":
        target[:, :, 4:12, 8:16] = 181 if arm == "Uniform" else square_world.lights(2, 443)
    layouts = np.full((2, 12), -1, np.int16)
    layouts[:, :2] = 34, 35
    layouts[1, 2] = 0
    samples = dict(starts=layouts, counts=np.arange(2, dtype=np.uint8), actions=np.array([b"U"]*2))
    samples[arm+"_0"] = target

    def full(value, dtype):
        return np.full((1000, 2), value, dtype)

    trace = {k: full(0 if k == "tied_frames" else 4, np.uint8) for k in scores.loop.COUNTS}
    trace.update({k: full(False, bool) for k in scores.loop.FLAGS})
    trace.update({k: full(0, np.int32) for k in scores.loop.SUMS})
    trace["command_correct"][:] = arm != "Off"
    trace["exact_frames"][6, 1] = trace["block_frames"][6, 1] = 0
    trace["false_positive" if arm == "Off" else "lit_below_threshold"][6, 0] = True
    monkeypatch.setattr(np, "load", lambda *args, **kwargs: nullcontext(trace))
    monkeypatch.setattr(scores, "read", lambda path: target)
    with ThreadPoolExecutor(2) as pool:
        rows, correct = scores.condition(Path("/synthetic/Noisy"), samples, arm, "0", pool)
    assert set(rows) == {"0", "1", "2", "5", "10", "50", "100", "1000"}
    assert correct[-1].all() and not correct[6, 1]
    assert rows["5"]["history"]["board"]["uninterrupted"] == 2
    final = rows["1000"]
    assert final["history"]["board"]["first_error"] == 7
    assert final["by_count"]["1"]["history"]["board"]["recovered"] == 1
    assert final["history"]["strict_command"]["uninterrupted"] == 1
    assert final["lit"] == (0 if arm == "Off" else 2)
    assert scores.texture.stability(final)["stable"]
