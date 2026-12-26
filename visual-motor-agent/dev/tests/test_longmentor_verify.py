"""Task 480. Catch resets at the handover and mistakes in blocked-move accounting."""
import numpy as np
import pytest

import longmentor_verify as audit


def test_prefix_requires_continuation_in_the_same_maze():
    now = dict(before=np.array([[0], [1], [2]]), after=np.array([[1], [2], [3]]),
               step=np.array([0, 1, 2]), game=np.zeros(3, int),
               hit=np.zeros(3, bool), timeout=np.zeros(3, bool))
    old = {k: x[:2].copy() for k, x in now.items()}
    audit.prefix(now, old, 2)
    now["step"][2] = 0
    with pytest.raises(ValueError, match="Restarted partial"):
        audit.prefix(now, old, 2)
    old["timeout"][1] = now["timeout"][1] = True
    now["game"][2] = 1
    audit.prefix(now, old, 2)
    now["before"][2] = 0
    with pytest.raises(ValueError, match="Cursor"):
        audit.prefix(now, old, 2)


def test_first_update_preserves_pending_pairs_and_excludes_new_result():
    film = np.arange(24+2*31)
    previous = film[:24+2*30]
    frames = audit.clip(film, 31)
    np.testing.assert_array_equal(frames[:-1], previous[-32:])
    assert frames[-1] == film[-2]


@pytest.mark.parametrize("event", ["hit", "timeout"])
def test_old_resets_limit_the_new_supervision(event):
    stream = dict(hit=np.zeros(22, bool), timeout=np.zeros(22, bool))
    stream[event][19] = True
    labels = audit.targets(stream, 20)
    assert labels.shape == (2, 2, 8)
    np.testing.assert_array_equal(labels.sum(-1), [[7, 6], [5, 4]])
    stream[event][19] = False
    stream[event][20] = True
    np.testing.assert_array_equal(audit.targets(stream, 20).sum(-1), [[8, 8], [7, 6]])


def test_repeats_continue_between_blocks_but_stop_at_timeout():
    n = 1002
    state = np.zeros((n, 3), np.int64)
    data = dict(game=np.arange(n)//32, step=np.arange(n)%32, actions=np.zeros(n, np.int8),
                before=state, actual=state, hit=np.zeros(n, bool), timeout=np.arange(n)%32 == 31,
                outcome=np.zeros((n, 64, 64), np.uint8))
    report = audit.live_scores(data, np.zeros(n, bool), np.zeros((32, 36)), np.full(32, 9))
    assert report["timeouts"] == 31 and report["unfinished_steps"] == 10
    assert report["repeated"] == n-32 and report["blocks"][1]["repeated"] == 2
    assert report["scored"] == n-31 and report["edge"] == n


def test_retention_thresholds_use_the_original_model():
    scores = {k: np.ones(v, bool) for k, v in dict(solved=280, shortest=231, wall=356).items()}
    assert audit.retained(scores)
    for values in scores.values():
        values[0] = False
        assert not audit.retained(scores)
        values[0] = True
