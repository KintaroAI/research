"""The dashboard uses post-verdict checkpoints and the video uses pre-verdict writers."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tencontest_media as m


def test_dashboard_uses_checkpoint_steps_and_fixed_metric_order(tmp_path):
    visits = [dict(steps=[j]*10) for j in range(500)]
    item = dict(pct=dict(paddle=5, food=2, poison=3, ball=4, A=1))
    tests = {str(t): dict(tick=t, active=[0, 2] if t else [], forced=[item]*10, Copy=item,
                          Auto=item, Pair=item if t else None) for t in m.SAVES}
    sample = dict(arms={"Cold": dict(visits=visits)}, tests=tests)
    trace = dict(ids=np.array([[0, 1, 2]]), after=np.array([[0, 2]]), errors=np.array([[0., .2, .1]]))
    m.dashboard(tmp_path, sample, trace)
    html = (tmp_path/"comparison.html").read_text()
    data = json.loads(html.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    assert data["ids"] == [[0, 1, 2]] and data["after"] == [[0, 2]]
    assert len(data["checks"]) == 15
    assert data["checks"][0]["pair"] is None and data["checks"][0]["steps"] == [0]*10
    assert data["checks"][1]["steps"] == [3]*10
    assert data["checks"][-1]["steps"] == [sum(range(500))]*10
    assert data["checks"][-1]["forced"][0] == [1, 2, 3, 4, 5]


def test_event_view_does_not_substitute_the_challenger():
    pixels = np.broadcast_to(np.array([11, 22, 33], np.uint8)[:, None, None, None], (3, 8, 64, 64))
    frames = np.broadcast_to(np.arange(48, dtype=np.uint8)[:, None, None], (48, 64, 64))
    p = m.event(48, [0, 1, 2], [0, 2], [0, .2, .1], pixels, frames, np.array([17, 17]+[0]*8), 0)
    for i, value in enumerate((39, 11, 22, 33, 47)):
        assert p.image.getpixel((2*(90+186*i), 410)) == (value,)*3
