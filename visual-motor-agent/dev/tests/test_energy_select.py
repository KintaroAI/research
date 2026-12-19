from fractions import Fraction

import energy_select as S


def test_consistent_permutation_and_worst_group():
    records = [dict(a=x, n=1000) for x in (8, 12, 989, 980)]
    assert S.minimum(dict(last_pure=records, court_path=1)) == Fraction(98, 100)
    assert S.minimum(dict(last_pure=records, court_path=0)) == Fraction(8, 1000)


def test_exact_ranking_and_duplicate_pair():
    scores = {"F": [98, 98], "A": [98, 98], "E": [99, 98], "D": [99, 98], "C": [100, 97]}
    identities = {"F": [1, 2], "A": [2, 1], "E": [3, 4], "D": [3, 4], "C": [4, 5]}
    got = S.rank(scores, identities)
    assert got["order"] == ["D", "E", "A", "F", "C"]
    assert got["duplicates"] == {"E": "D"}
    assert got["warm"] == ["D", "A"]
    assert S.runs(got["warm"], "Warm") == ["WarmD_s1", "WarmD_s2", "WarmA_s1", "WarmA_s2"]
