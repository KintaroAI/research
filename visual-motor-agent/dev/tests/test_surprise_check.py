"""Task 00308. Boundary and corruption cases for the independent audit."""
import numpy as np
import pytest

import surprise_check as C


def test_guard_only_on_occupied_matches_and_no_test_memory():
    x = np.array([.72, .69, 0.])
    x /= np.linalg.norm(x)
    sums, counts = np.diag([1., 1., 0.]), np.array([1, 1, 0])
    assert C.near(x, sums, counts, 1) == 1
    assert C.near(np.eye(3)[2], sums, counts, 1) == 2
    state = dict(sums=sums[None], counts=counts[None])
    routes = C.routes(state, {"A": np.stack([x, np.eye(3)[2], x])})
    np.testing.assert_array_equal(routes["A"], [[0, 2, 0]])
    np.testing.assert_array_equal(counts, [1, 1, 0])


def test_alarm_uses_strict_trigger_and_experienced_alternative():
    assert C.respond(0, [4, 1, 0], [1, 1, 0], [31, 32, 0]) == (0, False)
    assert C.respond(0, [3, 1, 0], [1, 1, 0], [32, 32, 0]) == (0, False)
    assert C.respond(0, [4, 3, 0], [1, 1, 0], [32, 32, 0]) == (1, True)
    assert C.respond(0, [4, 1, 0], [1, 1, 0], [32, 31, 0]) == (2, True)
    assert C.respond(0, [4, 4, 0], [1, 2, 0], [32, 32, 0]) == (2, True)
    assert C.respond(0, [4, 3.1, 0], [1, 1, 0], [32, 32, 0]) == (2, True)
    assert C.respond(0, [4, 4, 0], [1, 2, 0], [32, 32, 1]) == (0, True)
    assert C.respond(2, [1, 1, 4], [1, 1, 1], [32, 32, 32]) == (0, True)
    assert C.respond(2, [1, .5, 4], [1, 1, 1], [32, 32, 32]) == (1, True)


def test_only_actual_writer_receives_key_and_pre_update_cost():
    keys = np.tile([1., 0.], (34, 1))
    scores = np.full((34, 3, 2), .5, np.float32)
    # Round the component sum as float32 before comparing it with 3 times the mean.
    scores[32, 0] = [3., 1.e-8]
    scores[33, 0] = [4., 0.]
    scores[33, 1] = [5., 1.]
    saves = (0, 16000, 16500, 17000)
    surprise, events = C.replay(keys, scores, "Surprise", saves)
    baseline, none = C.replay(keys, scores, "Near", saves)
    assert not none and not baseline["alarm"].any()
    assert len(events) == 1 and events[0]["episode"] == 33
    assert events[0]["means"] == [1+2/32, 0., 0.]
    assert events[0]["counts"] == [33, 0, 0]
    assert surprise["chosen"][-1] == 1 and surprise["near"][-1] == 0
    np.testing.assert_array_equal(surprise["means"][-1], [1+2/32, 6, 0])
    np.testing.assert_array_equal(surprise["sums"][-1, :, 0], [33, 1, 0])
    assert baseline["means"][-1, 0] == 1+2/32+(4-1-2/32)/32
    for bad in (np.inf, np.nan, -1):
        scores[0, 2, 0] = bad
        with pytest.raises(ValueError):
            C.replay(keys, scores, "Surprise", saves)


def test_prefix_includes_divergence_evidence_but_excludes_its_updates():
    logs = {arm: dict(chosen=np.array([0, i, 0]), scores=np.arange(3), near=np.zeros(3),
                      losses=np.array([0, i, i])) for i, arm in enumerate(C.ARMS)}
    assert C.prefix(None, logs, saves=()) == (1, [1])
    logs["Near"]["scores"][1] += 1
    with pytest.raises(AssertionError):
        C.prefix(None, logs, saves=())


def test_primary_is_suffix_after_d_and_distinct_requires_an_unused_slot():
    assert len(C.SAVES) == 46
    chosen = np.repeat([0, 1, 2, 0, 1], [480, 192, 480, 240, 240])
    log = dict(chosen=chosen, alarm=np.zeros(1632, bool), near=chosen, events=[])
    arms = {}
    for name, joint in zip(C.ARMS, (60., 70.), strict=True):
        rows = {}
        for t in C.SAVES:
            pct = dict(A=82., D=80., Discs=45., poison=50., joint=joint if t>=264000 else 0.)
            rows[str(t)] = dict(auto=pct, key={**pct, "joint": 0.}, passed=t>=264000)
        arms[name] = C.summarize(log, rows)
    assert C.result(arms, 480, [480])["advance"]
    assert arms["Surprise"]["worst"]["joint"] == dict(pct=0., tick=240500)
    assert arms["Surprise"]["worst_required"]["joint"] == dict(pct=70., tick=264000)
    rows["264000"]["passed"] = False
    arms["Surprise"] = C.summarize(log, rows)
    assert arms["Surprise"]["all_ends"] and not C.result(arms, 480, [480])["advance"]
    rows["264000"]["passed"] = True
    chosen[0] = 1
    arms["Surprise"] = C.summarize(log, rows)
    assert not arms["Surprise"]["distinct"] and not C.result(arms, 480, [480])["advance"]
