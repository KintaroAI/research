"""Selection, native crops and independent score checks for task 00458."""
import numpy as np

from passdepth_media import (ARMS, HALF, MODELS, PAIRS, PASSES, SIGMAS, dashboard,
                             diagnostics, example, gallery, keys, panels)


def outcomes():
    return {(a, s): np.ones((2, 3, HALF), bool) for a in ARMS for s in SIGMAS}


def test_select_gain_and_disagreement_after_an_intact_first_pass():
    results = outcomes()
    result = results["Speckled", 0]
    result[:, 0, 0] = False    # Already broken before repetition.
    result[1, 0:2, 1] = False  # Only Ten succeeded.
    result[1, 0, 2] = False    # Both alternatives succeeded.
    result[1, 1:, 3] = False   # Neither alternative succeeded.
    assert diagnostics(results) == [("Speckled", 0, 2), ("Speckled", 0, 1)]


def test_selection_has_distinct_fallbacks_when_all_succeed_or_only_one_fails():
    results = outcomes()
    assert diagnostics(results) == [("Speckled", 0, 36), ("Uniform", 0, 13)]
    results["Speckled", 0][1, :, 36] = False
    assert diagnostics(results) == [("Uniform", 0, 13), ("Speckled", 0, 36)]
    results["Uniform", 0][1, 0, 8] = False
    assert diagnostics(results) == [("Uniform", 0, 8), ("Speckled", 0, 36)]


def test_new_layouts_added_at_all_counts_without_duplicate_bases():
    starts = np.full((11, PAIRS, 12), -1, np.int16)
    starts[:, :, :2] = (12, 35)
    starts[:, 60:, :2] = 34
    for k in range(11):
        starts[k, :, 2:k+2] = np.arange(k)
    ranks = np.resize(np.array(list("UDLRC"), "S1"), PAIRS)
    actions = np.tile(np.random.default_rng(45405).permutation(ranks), 11)
    rows = gallery(starts.reshape(-1, 12), np.repeat(np.arange(11), PAIRS), actions,
                   [("Speckled", 25, 29), ("Uniform", 0, PAIRS+29)])
    assert len(rows) == 11*7
    for n in range(11):
        group = rows[n*7:n*7+7]
        assert [r["base"] for r in group] == [36, 13, 28, 37, 31, 66, 29]
        assert group[-1]["start"][2:] == list(range(n))
        assert group[-1]["index"] == PAIRS*n+29


def test_example_uses_the_first_wrong_frame_and_matched_crop():
    rows = [dict(start=[7, 8, 14], action="D")]
    names = keys("Off", 25, 1000)
    stats = {n: dict(first=[[-1, -1, -1, -1]]) for n in names}
    stats[names[1]]["first"][0][2] = 14
    case = example(rows, stats, 0, "Off", 25)
    assert case["mistakes"] == [MODELS[1]] and case["focus"] == "Obstacle"
    stats[names[0]]["first"][0][0] = 3
    assert example(rows, stats, 0, "Off", 25)["cell"] == 3
    assert example(rows, stats, 0, "Off", 25, prefer_new=True)["cell"] == 14
    data = {n: np.zeros((1, 4, 64, 64), np.uint8) for n in names}
    for i, src in enumerate(data.values()):
        src[0, 2, 32:40, 24:32] = 122+i
        src[0, 2, 4:12, 18:26] = 48
    for i, (_, _, command, crop) in enumerate(panels(rows, data, case, 1000)):
        assert (command == 48).all() and (crop == 122+i).all()


def test_only_input_is_shared_and_template_assembled():
    assert len(set(keys("Off", 25, 0))) == 1
    for k in PASSES[1:]:
        assert len(set(keys("Uniform", 0, k))) == 3
    page = dashboard([], {}, {}, {}, [])
    assert "__" not in page and 'id="light"' in page and 'id="pass"' in page
    for fn in ("load", "paint", "readout", "chooseLayout", "render"):
        assert page.count("function "+fn+"(") == 1
