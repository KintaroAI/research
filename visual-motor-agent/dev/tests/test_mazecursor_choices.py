import numpy as np

from mazecursor_choices import analyze, choices
from mazecursor_eval import trace


def test_tied_plans_and_contact_at_or_before_timeout():
    starts = np.tile(np.array([0, 35, 1 << 30]), (4, 1))
    optimal = [3]*5+[1]*3
    stall = [0]*8
    plans = np.array([optimal, stall, optimal, stall])
    a = np.array([optimal+[1, 1, 4], [1]*4+[3]*5+[1, 4],
                  [3]+[0]*10, optimal+[1, 1, 1]])
    proposed, good, *_ = trace(starts, plans)
    after, _, hit, *_ = trace(starts, a)
    rows = dict(starts=starts, actions=a, proposed=proposed, optimal=good,
                predicted=plans, after=after, hit=hit)
    # The first command must agree at every start. Give the second and fourth plans
    # a correct first move followed by stationary or backward steps.
    for i in (1, 3):
        plans[i, 0] = a[i, 0]
    rows['proposed'], rows['optimal'], *_ = trace(starts, plans)
    assert choices(dict(starts=starts[:1], future=proposed[:1])) == dict(initial=1, through_eight=1)
    assert analyze(rows) == dict(without_feedback=2, with_feedback=3, both=1,
                                 from_plan_to_click=1, same_sequence=1, first_contact=1,
                                 repeated_immediately=1, moved_later=0, clicked_later=0)


def test_eventual_recovery_and_padding():
    starts = np.array([[0, 35, 1 << 30]])
    commands = np.array([[0]+[3]*5+[1]*5+[4, -1, -1]])
    after, good, hit, *_ = trace(starts, commands)
    counts = analyze(dict(starts=starts, actions=commands, proposed=after[:, :8], optimal=good[:, :8],
                          predicted=commands[:, :8], after=after, hit=hit))
    assert counts['first_contact'] == counts['moved_later'] == counts['clicked_later'] == 1
    assert counts['repeated_immediately'] == 0
