"""Task 00362. Verify the two boundaries and a route-only predictor counterfactual."""
import numpy as np

import decoy_check as D


def disrupted():
    w = np.full(D.LENGTH, 4, np.uint8)
    w[:12] = 0
    w[43:139] = 3
    w[256:288] = 3
    w[350:446] = 1
    keys = np.full_like(w, 255)
    keys[w == 0], keys[w == 3], keys[w == 1] = 1, 4, 2
    return dict(chosen=keys, writes=w, split=np.arange(len(w)) == 43, parent=1,
                rescued=np.zeros(len(w), bool))


def test_only_same_rule_histories_can_count_towards_f():
    result = D.coverage(np.zeros(54, np.uint8), disrupted(), D.LENGTH)
    assert result["incoming"]["total"] == result["transition"]["total"] == 31
    assert result["decoy"]["total"] == 225 and result["pure"]["total"] == 5969
    assert result["decoy"]["confirmed"] == [0, 0, 0, 64]
    assert result["mixed"]["writes"] == [12, 0, 0, 31]
    assert result["mixed"]["committed"] == 0
    assert result["pure"]["writes"] == [0, 96, 0, 1]
    assert result["pure"]["wrong_committed"] == 64 and result["inherited_tail"]["committed"] == 32


def test_retired_slot_acceptance_is_distinct_from_key_updates():
    record = disrupted()
    record["chosen"][[31, 152]] = 1
    result = D.coverage(np.zeros(54, np.uint8), record, 256)
    assert result["decoy"]["keys"][1] == 2 and result["decoy"]["incorporated"][1] == 1
    assert result["pure"]["total"] == result["transition"]["total"] == 0


def test_only_new_rule_is_forced(monkeypatch):
    def check(slots, keys, truth, copied):
        assert (keys["D"] == 1).all() and (keys["F"] == 3).all()
        return dict(Key=dict(DF=42))
    monkeypatch.setattr(D.N, "scores", check)
    keys = dict(D=np.ones(896, np.uint8), F=np.full(896, 4, np.uint8))
    assert D.paired([], keys, {}, {})["DF"] == 42 and (keys["F"] == 4).all()


def test_previous_floors_and_changed_cell_floor_both_matter():
    pct = dict(DF=60, joint=60, D=80, E=80, Discs=45)
    k = dict(pct=pct, paddle=dict(hits=70, n=100))
    assert not D.grade(dict(Key=k))
    pct.update(D=79, DF=59)
    k["paddle"]["hits"] = 69
    assert set(D.grade(dict(Key=k))) == {"D", "DF", "paddle"}
