import liveagain as other
import livefive as original
import livefive_check as audit


def test_recording_is_only_change():
    assert other.FRAMES == audit.MOVIES[321][0] != original.FRAMES
    assert other.SEED == 321
    for field in ("ARMS", "FULL", "SAVES", "STRIDE", "Router", "load_weights"):
        assert getattr(other, field) is getattr(original, field)
