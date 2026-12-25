from cursorboost_train import Boost, Dip, RATE


def test_dip_renews_without_stacking():
    dip = Dip()
    rates = [dip.rate(t, t in (3, 5, 11)) for t in range(1, 16)]
    assert rates == [RATE]*2 + [1.5e-6]*6 + [RATE]*2 + [1.5e-6]*4 + [RATE]


def test_dip_and_boost_have_mirrored_windows_and_equal_base():
    boost, dip = Boost(), Dip()
    for t in range(1, 51):
        hit = t in (15, 18, 25, 29, 43)
        high, low = boost.rate(t, hit), dip.rate(t, hit)
        assert high + low == 2 * RATE
        assert (high > RATE) == (low < RATE)
        if hit or t in (19, 20, 21, 28, 32, 46):
            assert low == 1.5e-6
        if t in (1, 14, 22, 24, 33, 42, 47):
            assert low == RATE
