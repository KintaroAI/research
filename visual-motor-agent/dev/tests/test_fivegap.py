import fivegap as G
import five_check as C
import five_train as B


def test_only_the_motion_visit_is_extended():
    assert len(G.PLAN) == 624
    assert G.PLAN[:144] == B.PLAN[:144]
    assert G.PLAN[576:] == B.PLAN[144:]
    assert G.PLAN[96:576] == tuple(("Discs", j) for j in range(960, 1440))
    assert G.SAVES[-1] == 312000
    assert G.ARMS == B.ARMS
    B.A.check_schedule(G.PLAN)


def test_measurements_include_late_gap_and_first_returns():
    ends, required, plan = C.schedule(G.VISITS)
    assert ends == (0, 24000, 48000, 288000, 300000, 312000) and G.PLAN == plan
    assert G.SAVES == tuple(sorted(set(required) | {96000, 144000, 168000, 240000, 264000}))
    assert {288500, 300500}.issubset(G.SAVES)
