"""Only completed visits may contribute to forgetting."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tilelife_media as media


def test_gap_matching_excludes_first_or_trailing_partial_visit():
    data = dict(ticks=list(media.TICKS), visits=list(media.VISITS), worlds={})
    for i, (w, kinds) in enumerate(media.KINDS.items()):
        pairs = [[t, t+2000] for t in range(2000+2000*i, 48000, 4000)]
        world = data["worlds"][w] = dict(gaps=pairs, late=pairs[-6:])
        def levels(t):
            return {m: dict(pct={k: t/1000 for k in kinds}) for m in media.METHODS}
        for a in media.ARMS:
            world[a] = dict(checks={str(t): levels(t) for t in media.TICKS},
                            mean=levels(36000-2000*i), retained=levels(38000-2000*i))
    checked = media.history(data)
    assert len(checked["gaps"]["Discs"]) == 12
    assert checked["gaps"]["Breakout"][0] == [4000, 6000]
    assert checked["gaps"]["Breakout"][-1] == [44000, 46000]
    data["worlds"]["Breakout"]["Local"]["mean"]["Hard"]["pct"]["ball"] += 1
    with pytest.raises(ValueError, match="six complete"):
        media.history(data)
    data["worlds"]["Breakout"]["gaps"].insert(0, [0, 2000])
    with pytest.raises(ValueError, match="Retention"):
        media.history(data)
