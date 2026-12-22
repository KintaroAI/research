"""Reserve branch audit tests using only synthetic CPU states and forecasts."""
import copy

import numpy as np
import pytest
import torch

from loop_model import Adam, Loop
import reserve_audit as A
from shift_data import render
from world.printed_world import ALPHABET


def test_inherited_clocks_and_frozen_shared_state():
    model = Loop("Budget", "cpu")
    adam = Adam(model)
    for name in A.BRANCH:
        adam.state[name][-1].flatten().copy_(torch.tensor([2.,5250.,5250.,2.]))
    before = dict(model=model.state_dict(), adam=adam.state)
    after = copy.deepcopy(before)
    A.compare(before, after, 0)
    for name in A.BRANCH:
        after["model"][name][0].add_(.1)
        after["adam"][name][-1][0] += 125
    A.compare(before, after, 125)
    with pytest.raises(ValueError, match="clock"):
        A.compare(before, after, 124)
    after["adam"]["bias"][0][2].add_(.1)
    with pytest.raises(ValueError, match="protected slot"):
        A.compare(before, after, 125)
    after["adam"]["bias"][0][2].zero_()
    after["model"]["head"].add_(.1)
    with pytest.raises(ValueError, match="frozen state"):
        A.compare(before, after, 125)


def test_ordered_route_masks_and_per_window_predictions():
    marker = A.split(np.arange(6400) >= 4864)
    assert {k: len(x) for k,x in marker.items()} == dict(A=896,D=896,O=512,Discs=1024,R=1536,N=1536)
    with pytest.raises(ValueError, match="routing mask"):
        A.split(np.zeros(6400, np.uint8))
    before = {k: np.zeros(len(on), np.uint8) for k,on in marker.items()}
    control = copy.deepcopy(before)
    control["N"][:] = 1
    choices = A.split(np.zeros(6400, bool))
    A.check_routes(before, control, before, marker, choices, 0)
    choices["N"][::2] = True
    choices["R"][0] = True
    learned = {k: on.astype(np.uint8) for k,on in choices.items()}
    A.check_routes(before, control, learned, marker, choices, 500)
    with pytest.raises(ValueError, match="before adaptation"):
        A.check_routes(before, control, learned, marker, choices, 0)
    with pytest.raises(ValueError, match="Active N"):
        A.check_routes(before, control, before, marker, choices, 500)
    learned["R"][1] = 1
    with pytest.raises(ValueError, match="Unselected R"):
        A.check_routes(before, control, learned, marker, choices, 500)
    control["O"][0] = 1
    with pytest.raises(ValueError, match="Marker O"):
        A.check_routes(before, control, learned, marker, choices, 500)


def test_misdirected_orders_report_individual_errors():
    pages = render(np.zeros((2, 16), np.uint8))
    wrong = render(np.ones((2, 16), np.uint8))
    choices = dict(R=np.array([False, True]))
    labels = dict(R=np.full((2,16), ALPHABET.index("a")))
    result = A.false_positives(dict(R=pages), dict(R=wrong), choices, labels)
    assert result == dict(R=dict(windows=1, n=16, errors=16, before_errors=0))


def test_floor_applies_individually_to_each_long_delay():
    def counts(h, n):
        return dict(counts=dict(both=dict(hits=h, n=n)))

    row = counts(11674, 12288)
    row["gaps"] = {k: counts(1844, 2048) for k in ("12","16")}
    assert A.meets_threshold(row)
    row["gaps"]["16"] = counts(1843, 2048)
    assert not A.meets_threshold(row)
    row["gaps"]["16"] = counts(2048, 2048)
    row["counts"]["both"]["hits"] = 11673
    assert not A.meets_threshold(row)
