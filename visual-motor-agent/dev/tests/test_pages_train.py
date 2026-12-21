"""Task 00235. World schedule, pre-swap winner eligibility and checkpoint windows."""
import json

import numpy as np
import pytest

from pages_teams import activity
from pages_train import DOMAIN, END, PROBES, STEPS, UPDATES, schedule


def test_blocks_and_exposure():
    for seed, pair in [(1, ("court", "discs")), (2, ("discs", "court"))]:
        names = schedule(seed)
        assert len(names) == 492 and len(names)*500 == END
        assert names == tuple(np.repeat((pair+("text",))*30 + pair*15 + ("text",)*3, 4))
        assert names.count("court") == names.count("discs") == 180
        assert names.count("text") == 132
        assert names[359] == "text" and "text" not in names[360:480]
        assert names[480:] == ("text",)*12
    assert (UPDATES, PROBES) == (230748, 14759)
    assert all(t % 2000 == 0 for t in STEPS)
    with pytest.raises(ValueError):
        schedule(3)


def test_pre_swap_votes_and_ties(tmp_path):
    plan = schedule(1)
    (tmp_path / "info.json").write_text(json.dumps(dict(episodes=plan)))
    origins = np.arange(298, 360) * 500 + 23
    ids = np.full((len(origins), 4), 19)
    for i, t in enumerate(origins):
        d = DOMAIN.index(plan[t//500])
        ids[i, :3] = [9, 10, d]
    # Outsider has lowest error, all incumbents tied, so the lowest incumbent ID wins.
    errors = np.ones_like(ids)
    errors[:, 3] = 0
    np.savez(tmp_path / "contests_180000.npz", ids=ids, errors=errors, origin=origins)
    np.savez(tmp_path / "training_180000.npz", starts=origins-23, ids=ids[:, :3])
    stats = activity(tmp_path)
    for i, key in enumerate(DOMAIN):
        row = stats["late"][key]
        assert row["team"][0] == i
        assert row["wins"][i] == row["updates"] == row["contests"] == 20
        assert sum(row["active"]) == 60
        assert row["active"][i] == row["active"][9] == row["active"][10] == 20
        assert stats["first"][key]["contests"] + stats["last"][key]["contests"] == 20
