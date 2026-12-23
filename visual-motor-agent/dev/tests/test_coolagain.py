import coolagain as new
import livecool as original
import livefive_check as audit


def test_changes_movie_only():
    assert new.SEED == 321 and new.FRAMES == audit.MOVIES[321][0]
    assert new.FRAMES != original.FRAMES
    for field in ("ARMS", "Router", "Cooldown", "STRIDE", "SAVES", "FULL", "load_weights"):
        assert getattr(new, field) is getattr(original, field)
