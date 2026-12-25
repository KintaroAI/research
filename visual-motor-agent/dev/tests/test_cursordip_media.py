"""Task 00443. Verify both directions of the rate change and viewer shortcuts."""
import numpy as np
import pytest

import cursordip_media as media


@pytest.mark.parametrize("changed", [1.5e-6, 4.5e-6])
def test_rate_triggers_and_renews_on_the_click_then_returns_to_base(changed):
    rows = [dict(result=r) for r in ("Missed click", "Clicked", "Moved", "On target", "Clicked",
                                     "Missed click", "Collision", "Board edge", "Moved")]
    rates = np.array([3.e-6]+[changed]*7+[3.e-6], np.float32)
    assert media.pulse.phases(rows, rates, changed) == 7
    assert [r["pulse"] for r in rows] == [0, 1, 2, 3, 1, 2, 3, 4, 0]
    with pytest.raises(ValueError, match="learning rate"):
        media.pulse.phases(rows, rates, 6.e-6-changed)


def test_demonstrate_the_same_click_then_a_later_difference():
    live = {arm: [dict(a="U", pulse=0) for _ in range(20)] for arm in media.PAIR}
    for i in range(4):
        live["Dip"][4+i]["pulse"] = i+1
    assert list(media.windows(live)) == [(2, 10, 4)]
    live["Dip"][14]["a"] = "C"
    assert list(media.windows(live)) == [(2, 10, 4), (13, 18, 14)]
    live["Dip"][6]["a"] = "C"
    assert list(media.windows(live)) == [(2, 10, 4)]


def test_template_has_all_three_rates_and_frozen_comparisons():
    s = media.template()
    assert s.count("__DATA__") == 1 and "<!-- " not in s
    assert "VM 00428" in s and "VM 00425" not in s and "Trace" not in s
    assert s.count('class="cluster pickers"') == 2
    for key in ("liveNav", "testNav", "matched", "streams", "tests", "exposure", "periods"):
        assert s.count('id="'+key+'"') == 1
    assert 'compare("Constant","Dip")' in s and "Next renewal" in s and "Next return to base" in s
    assert all(s.count(value) >= 2 for value in ("0.000003", "0.0000045", "0.0000015"))
