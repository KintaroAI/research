"""Small synthetic raw feedback, live games and decision thresholds."""
import hashlib

import numpy as np
import pytest

import selfplay_scores as s


def patches(commands):
    result = np.zeros((len(commands), 4, 5, 8, 8), np.float32)
    for i, code in enumerate(commands):
        if code != "?":
            result[i, :, s.COMMANDS.index(code)] = .75
    return result


def test_raw_decisions_do_not_round_or_break_ties():
    p = np.full((3, 4, 5, 8, 8), .25, np.float32)
    p[0, 2, 1, 3, 1] = np.nextafter(np.float32(.25), np.float32(1))
    p[1, :, 2:4] = .75
    p[2, :, 4] = .9
    assert s.decode(p).tolist() == [b"D", b"?", b"C"]
    assert s.standard.decode((p*255).round().astype(np.uint8))[0] == b"?"
    p[0, 0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        s.decode(p)


def test_raw_history_includes_all_alternatives_and_both_goals():
    starts = np.array([[0, 1, 2], [1, 1, -1]], np.int16)
    images = np.arange(9, dtype=np.uint8).reshape(3, 3, 1, 1)*np.ones((64, 64), np.uint8)
    x = np.zeros((2, 24, 4, 5, 8, 8), np.float32)
    x[0, :4] = patches("RCRC")
    x[1, 0] = patches("C")[0]
    x[0, 0, 2, 1, 5, 7] = .2345
    result = s.raw_paths(starts, x, images)
    assert result["hit"].tolist() == [[2, 4], [1, 0]]
    assert result["boards"][1, 1].tolist() == [1, 1]
    assert result["boards"][0, 4].tolist() == [2, 2]
    assert s.all_moves(result["boards"], result["actions"], {"moves": 5}) == 5
    trajectory = [(0, 1), (1, 1), (1, 2), (2, 2)]
    history = [images[0, 1].astype(np.float32)]*24
    h = hashlib.sha256()
    h.update(np.array([history, [images[1, 1]]*24], np.float32))
    for i, (old, new) in enumerate(zip(trajectory, trajectory[1:])):
        feedback = np.stack([images[old]]*4).astype(np.float32)
        for j in range(5):
            feedback[:, 4:12, 8+j*10:16+j*10] = x[0, i, :, j]*255
        history = history[8:]+list(feedback)+[images[new].astype(np.float32)]*4
        h.update(np.stack(history))
    assert result["history_sha256"] == h.hexdigest()


def test_click_at_last_allowed_decision_starts_fresh_budget():
    starts = np.array([[0, 1, 2], [0, 1, 2]], np.int16)
    x = np.zeros((2, 24, 4, 5, 8, 8), np.float32)
    x[0] = patches(("?"*10+"RC")*2)
    r = s.raw_paths(starts, x, np.zeros((3, 3, 64, 64), np.uint8))
    assert r["hit"].tolist() == [[12, 24], [0, 0]]
    assert s.all_moves(r["boards"], r["actions"], {"moves": 36}) == 4


def test_crossings_strict_and_five_point_change_inclusive():
    samples = [(0, 180, 200, 200), (1, 171, 95, 100), (2, 143, 79, 100),
               (4, 144, 160, 200), (8, 180, 100, 100),
               (75000, 171, 190, 200), (100000, 171, 96, 100)]
    rows = {str(t): dict(held=dict(n=180, hit=h, correct_moves=m, moves=n)) for t, h, m, n in samples}
    ticks = [x[0] for x in samples]
    trial = s.thresholds(rows, ticks)
    assert trial["thresholds"]["first"]["95"] == dict(below=[2], recovered=[8])
    assert trial["thresholds"]["first"]["100"] == dict(below=[1, 75000], recovered=[8])
    assert trial["thresholds"]["moves"]["80"] == dict(below=[2], recovered=[4])
    assert trial["sustained"] == dict(first=True, moves=False, either=True)
    rows["0"]["held"]["correct_moves"] = 150
    assert s.thresholds(rows, ticks[:2])["thresholds"]["moves"]["80"]["below"] == [0]
    assert s.thresholds(rows, ticks[:-1])["sustained"]["either"] is None


def test_live_resets_reserved_visits_and_unfinished_attempt():
    legal = np.array([(c, t) for c in (0, 1, 2) for t in (0, 1, 2) if c != t])
    rng = np.random.default_rng(43401)
    before, after, reset, codes = [], [], [], []
    for episode in range(3):
        c, target = legal[rng.integers(6)]
        middle = rng.choice(legal[legal[:, 0] == target, 1])
        last = rng.choice(legal[legal[:, 0] == middle, 1])
        if episode != 1:
            # An off-course move into a reserved board, then repeated wrong clicks.
            actions = "D"+"C"*(11 if episode == 0 else 0)
            if episode == 0:
                held = np.array([[c+6, target]])
        else:
            def walk(a, b):
                return ("R" if a < b else "L")*abs(b-a)+"C"
            actions = walk(c, target)+walk(target, middle)
        turns = iter([middle, last])
        for i, command in enumerate(actions):
            before.append([c, target])
            reset.append(i == 0)
            codes.append(command)
            c += {"C": 0, "D": 6, "L": -1, "R": 1}[command]
            if c == target and command == "C":
                target = next(turns)
            after.append([c, target])
    data = dict(before=np.array(before, np.uint8), after=np.array(after, np.uint8),
                reset=np.array(reset), actions=np.array(codes, "S1"), squares=patches(codes))
    row = s.live_summary(data, held, legal, (0, 5, 12, len(codes)))
    total = row["totals"]
    assert row["first_error"] == row["first_timeout_start"] == row["first_held_after"] == 1
    assert row["first_timeout"] == 12 and row["first_held_before"] == 2
    assert total["goals"] == 3 and total["episodes"] == 2 and total["hits"] == 2
    assert total["first_hits"] == total["both"] == 1 and total["incorrect_repeats"] == 10
    assert total["correct_moves"] == len(codes)-13 and total["held_before"] == 11
    assert row["distinct_boards"] == 1 and row["intervals"][1]["timeouts"] == 1
    assert sum(r["incorrect_repeats"] for r in row["intervals"]) == 10
    data["reset"][12] = False
    with pytest.raises(ValueError, match="reset"):
        s.live_summary(data, held, legal, (0, len(codes)))
