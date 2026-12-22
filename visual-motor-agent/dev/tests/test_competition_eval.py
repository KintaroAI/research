"""Task 00333. E uses the same glyphs and positions as D, with different answers."""
import json

import numpy as np
import pytest

import competition_eval as E


def test_all_d_and_e_answers_conflict_on_matching_boards(monkeypatch):
    target = E.targets()
    assert target["D"].shape == target["E"].shape == (896, 16)
    assert np.count_nonzero(target["D"] != target["E"]) == 14336
    wrong = E.I.exam()
    wrong["future"][0, 0, 6, 0] = E.cross_data.exam("D")["future"][0, 0, 6, 0]
    monkeypatch.setattr(E.I, "exam", lambda: wrong)
    with pytest.raises(ValueError, match="disagree"):
        E.targets()


def test_same_position_joint_and_replacement_on_d_histories_only():
    truth = {"D": np.array([[1, 2], [3, 4]]), "E": np.array([[5, 6], [7, 8]])}
    guesses = {w: np.zeros((3, 2, 2), int) for w in truth}
    guesses["D"][0, 0] = [1, 6]
    guesses["D"][1, 1] = [3, 0]
    guesses["E"][1, 0] = [5, 6]
    guesses["E"][2, 1] = [3, 8]
    choices = {"D": np.array([0, 1], np.uint8), "E": np.array([1, 2], np.uint8)}
    assert E.compare(guesses, truth, choices) == dict(
        D=2, E=3, both=1, replacement=1, choice=[0, 1, 1])
    choices["E"][0] = 3
    with pytest.raises(ValueError, match="choices"):
        E.compare(guesses, truth, choices)


def test_extra_scores_match_decoded_pixels_and_use_each_rules_own_choice(tmp_path, monkeypatch):
    # One slot predicts D everywhere, another always answers E.
    pages = [case["future"][:, :, 6].reshape(896, 16)
             for case in (E.cross_data.exam("D"), E.I.exam())]
    d, e = map(E.cross_data.render, pages)
    pixels = np.stack((d, e, d))
    sample = np.zeros((3, 2, 8, 64, 64), np.uint8)
    sample[:, :, 6] = pixels[:, [0, 384]]
    tick = E.I.SAVES[-1]
    routes = {w+"_route": np.zeros((len(E.I.SAVES), n), np.uint8)
              for w, n in {**E.base.ROWS, "E": 896}.items()}
    routes["E_route"][-1] = 1
    np.savez(tmp_path/"selection.npz", **routes)
    for world, name, automatic in (("D", "test", 1), ("E", "extra", 2)):
        loss = np.ones((3, 896, 2), np.float32)
        loss[automatic] = 0
        arrays = dict(loss=loss, pixels=pixels, sample=sample, choice=E.base.choose(loss))
        np.savez(tmp_path/f"{name}_{tick}.npz", **{world+"_"+k: x for k, x in arrays.items()})

    def original(folder, ticks, n, workers, keys):
        assert list(ticks) == [tick] and set(keys[tick]) == set(E.base.WORLDS)
        old = {name: {"D": {"correct": correct}} for name, correct in
               zip(("Key", "Auto", *E.base.FORCED), (14336, 0, 14336, 0, 14336), strict=True)}
        E.archive(folder/f"test_{tick}.json", old, False)

    monkeypatch.setattr(E.base, "score", original)
    E.score(tmp_path, [tick], 1)
    rows = json.loads((tmp_path/f"extra_{tick}.json").read_text())
    assert rows["Key"] == dict(D=14336, E=14336, both=14336, replacement=0, choice=[0, 896, 0])
    assert rows["Auto"] == dict(D=0, E=0, both=0, replacement=14336, choice=[0, 0, 896])
    assert rows["Second"] == dict(D=0, E=14336, both=0, replacement=14336, choice=[0, 896, 0])
    assert rows["First"]["D"] == rows["Third"]["D"] == 14336
    assert rows["First"]["both"] == rows["Third"]["both"] == 0
    sample[:, :, 6] = 0
    np.savez(tmp_path/"bad.npz", E_loss=loss, E_choice=E.base.choose(loss),
             E_pixels=pixels, E_sample=sample)
    with pytest.raises(AssertionError):
        E.answers(tmp_path/"bad.npz", "E")
