import liveonce as original
import livefive_check
import onceagain


def test_same_sparse_policy_new_stream():
    for k in ("ARMS", "Router", "SAVES", "FULL", "decisions", "STRIDE", "compare"):
        assert getattr(original, k) is getattr(onceagain, k)
    assert onceagain.SEED == 321
    assert onceagain.FRAMES == livefive_check.MOVIES[321][0] != original.FRAMES
