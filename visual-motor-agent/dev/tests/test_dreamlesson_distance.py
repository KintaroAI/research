from dreamlesson_distance import coverage


def test_corrections_and_missed_opportunities():
    starts = [(0, 1, 0), (0, 2, 0), (0, 5, 0), (0, 5, 0)]
    actual = [(0, 1, 0), (1, 2, 0), (0, 5, 0), (1, 5, 0)]
    rows = coverage(starts, actual, [3, 0, -1, -1])
    assert rows[1]['better'] == rows[2]['worse'] == 1
    assert rows['5+'] == dict(eligible=2, suboptimal=1, lessons=0, better=0, worse=0)
