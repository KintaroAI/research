"""Task 00445. Confirm displayed schedules and choose the first detour unique to each."""
import numpy as np
import pytest

import cursormean_media as media


def test_summary_requires_both_matched_means_and_only_reward_can_discount():
    arms = {name: dict(exposure=dict(mean_penalty=media.MEAN, reduced=0)) for name in media.ARMS}
    d = dict(number=430, arms=arms)
    assert tuple(media.students(d)["arms"]) == ("Control", "Slow", "Reward", "Mean")
    arms["Mean"]["exposure"]["reduced"] = 1
    with pytest.raises(ValueError, match="Unexpected discount"):
        media.students(d)
    arms["Mean"]["exposure"]["reduced"] = 0
    arms["Reward"]["exposure"]["mean_penalty"] = .5715
    with pytest.raises(ValueError, match="Different mean"):
        media.students(d)


def test_mean_penalty_remains_constant_after_success():
    rows = [dict(result=r) for r in ("Clicked", "Moved", "Collision", "Clicked", "Missed click")]
    p = np.full(len(rows), media.MEAN, np.float32)
    gap = np.arange(len(rows)*2, dtype=np.float32).reshape(-1, 2)
    assert media.teach.attach(rows, "Mean", p, gap, base=media.MEAN) == 0
    assert all(r["pulse"] == 0 for r in rows)
    assert [r["mse"] for r in rows] == gap.tolist()
    p[0] = .1
    with pytest.raises(ValueError, match="click history"):
        media.teach.attach(rows, "Mean", p, gap, base=media.MEAN)


def test_examples_only_use_detours_and_include_wins_on_each_side():
    games = {name: {media.END: dict(block=[dict(h=[0]) for _ in range(360)],
                                 empty=[dict(h=[4, 9]) for _ in range(360)])} for name in media.ARMS}
    out = list(media.examples(games))
    assert [(kind, i) for kind, i, _, _ in out] == [("block", 0), ("empty", 0)]
    for arm, ids in (("Mean", (71, 81, 89, 150)), ("Reward", (81, 121, 145, 216)), ("Control", (72,))):
        for i in ids:
            games[arm][media.END]["block"][i] = dict(h=[7])
    games["Control"][media.END]["empty"][5] = dict(h=[4, 0])
    out = list(media.examples(games))
    assert [(kind, i) for kind, i, _, _ in out] == [("block", 17), ("block", 49), ("empty", 5)]
    assert "Mean solved" in out[0][-1] and "Reward solved" in out[1][-1]


def test_viewer_focuses_on_timing():
    s = media.template()
    assert s.count("__DATA__") == 1 and "<!-- " not in s
    assert "VM 00430" in s and "VM 00429" not in s
    assert "0.571546" in s and "x.mean_penalty.toFixed(6)" in s
    assert 'compare("Reward","Mean")' in s and '["Slow","Mean"]' in s
    assert media.PAIR == ("Reward", "Mean")
    assert '["Control","Mean"]' in s and 'name==="Mean"?d.arms.Mean.exposure.mean_penalty' in s
    assert "Next renewal" in s and "Next full penalty" in s
    assert "Frozen keeps" not in s and "Original teacher" not in s
    assert len({media.shared.COLORS[n] for n in media.ARMS}) == 4
