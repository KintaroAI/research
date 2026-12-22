import numpy as np
import pytest

import peak_media as M


def test_first_eight_changes_excluded_from_peak():
    frames = np.zeros((100,1,1),np.uint8)
    frames[31+15] = 255
    q = M.window(frames,np.arange(69),40)
    assert q.jumps[7]==255 and q.near==255
    q = M.window(frames,np.arange(69),41)
    assert q.jumps[7]==255 and q.near==0
    assert q.far==255/24


def test_source_jumps_do_not_determine_visual_evidence():
    f = np.zeros((66,1,1),np.uint8)
    q = M.window(f,np.arange(35)[::-1],35)
    assert q.seams.all() and q.near==q.far==0
    assert q.targets.tolist()==list(range(4,36))
    with pytest.raises(ValueError):
        M.window(f,np.arange(35),32)
