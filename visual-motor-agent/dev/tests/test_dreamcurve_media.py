"""Task 00484. Separate prefix reliability, recoveries and terminal hits."""
import numpy as np
import pytest

import dreamcurve_media as media


def test_eligibility_and_prefix_treat_hits_and_recoveries_separately():
    q = dict(hit=np.array([3, 0, 2]), first_error=np.array([0, 2, 1]),
             exact=np.array([[1, 1, 0, 0], [1, 0, 1, 1], [0, 0, 0, 0]], bool))
    x = media.count(q)
    assert x["count"] == [3, 2, 1, 1]
    assert x["prefix"] == [2, 1, 0, 0]
    assert x["exact"] == [2, 1, 1, 1]
    assert x["first_error"] == [1, 1, 0, 0]
    assert x["finished"] == [0, 1, 2, 2] and x["clean"] == [0, 0, 1, 1]
    q["exact"][0, 2] = True
    with pytest.raises(ValueError, match="terminal"):
        media.count(q)


def test_guide_checks_eligibility_threshold_and_tested_horizons():
    row = dict(count=[288]*32, prefix=[260]*14+[259]*18)
    assert media.guide(row) == 8
    row["count"][7:] = [287]*25
    assert media.guide(row) == 4
    row["prefix"] = [259]*32
    assert media.guide(row) == 0


def test_false_hit_uses_previous_dream_and_skips_real_success():
    starts = np.array([[0, 2, 0]])
    shape = (1, 32)
    game = dict(actions=np.zeros(shape, dtype=np.int8), hit=np.zeros(1, int), first_error=np.ones(1, int),
                after=np.zeros((*shape, 3), int), exact=np.zeros(shape, bool),
                decoded=np.zeros((*shape, 3), int))
    game["actions"][0, [0, 1, 4, 5]] = 4
    game["decoded"][0, :4] = [[-1, -1, 0], [1, 2, 0], [1, 2, 0], [1, 1, 0]]
    game["decoded"][0, 4] = [2, 1, 0]
    models = [{k: game for k in media.MODES}]*2
    cases = lambda: media.candidates(dict(starts=starts), {60000: models})[60000]["free"]
    assert cases()["Student sees a false hit"] == (0, 5)
    game["hit"][0] = 5
    assert "Student sees a false hit" not in cases()
