import dstart as D
import five_check as V
import five_train as B


def test_only_first_two_visits_change():
    assert D.PLAN[:48] == B.PLAN[48:96]
    assert D.PLAN[48:96] == B.PLAN[:48]
    assert D.PLAN[96:] == B.PLAN[96:]
    assert D.SAVES == B.SAVES
    assert len(set(D.PLAN)) == len(D.PLAN) == 192
    assert B.ARMS == D.ARMS
    B.A.check_schedule(D.PLAN)


def test_independent_visit_clock_and_disjoint_new_letters():
    endpoints, saves, plan = V.schedule(D.VISITS)
    assert endpoints == (0, 24000, 48000, 72000, 84000, 96000)
    assert saves == D.SAVES and plan == D.PLAN
    assert all(w != "D" for w, _ in plan[48:168])
    assert plan[168] == ("D", 48)
