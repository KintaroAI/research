import copy
import numpy as np
import pytest
import torch

import parts as P
from parts_tables import decision


def test_source_components_all_masks():
    cfg = dict(clip=4, tokens=16, block=8, wide=1, joint=1, layers=1, depth=2, d_model=16, code=4)
    old = P.E.L.Model(cfg)
    fresh = copy.deepcopy(old)
    with torch.no_grad():
        for p in old.parameters():
            p.fill_(1.)
        for p in fresh.parameters():
            p.fill_(2.)
    for mask in P.MASKS:
        live = copy.deepcopy(fresh)
        P.assign(live, old, mask)
        for name, p in live.named_parameters():
            idx = ("eye", "predictor", "hand").index(name.split(".")[0])
            assert (p == (1. if mask[idx] == "F" else 2.)).all()
    with pytest.raises(ValueError):
        P.assign(live, old, "FF")


def test_inclusive_lead_and_all_pair_bound():
    total = np.full((4, 2), 100)
    ref = np.full((4, 2), .3)
    a = ref + .03
    top = ref + .06
    assert decision(a, ref, top, total) == (True, True)
    a[0, 0] = .32
    assert decision(a, ref, top, total) == (True, False)
    a[1, 1] = .32
    assert decision(a, ref, top, total) == (False, False)
    assert decision(a, ref, ref, total) == (False, True)
