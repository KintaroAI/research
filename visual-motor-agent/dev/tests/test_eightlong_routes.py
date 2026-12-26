import numpy as np
import pytest

from eightlong_routes import route, targets


def test_initial_route():
    assert route(0, 5, 3) == 'detour'
    assert route(30, 0, 12) == 'detour'
    assert route(0, 8, 2) == 'alternative'
    assert route(0, 8, 6) == 'clear'
    assert route(8, 0, 6) == 'alternative'


def test_uses_starts_and_excludes_pending():
    data = dict(before=np.full((20, 3), [0, 8, 2]), hit=np.zeros(20, bool), timeout=np.zeros(20, bool))
    data['before'][0] = [0, 4, 1]
    data['before'][12] = [0, 8, 6]
    data['timeout'][11] = True
    data['hit'][15] = True
    assert targets(data) == dict(completed=dict(detour=dict(clicks=0, timeouts=1),
                                               clear=dict(clicks=1, timeouts=0),
                                               alternative=dict(clicks=0, timeouts=0)), pending_ticks=4)
    data['timeout'][9] = True
    with pytest.raises(ValueError):
        targets(data)
