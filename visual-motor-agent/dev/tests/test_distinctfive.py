"""Pin the different parents and their overlap exclusions."""
import pytest
import distinctfive as d


def test_sources():
    assert tuple(d.DIGESTS) == (960000, 959500, 720000, 963000, 972000)
    assert len(set(d.DIGESTS.values())) == 5
    assert d.CLOCKS == [469*i for i in (1920, 1919, 1440, 1926, 1944)]
    assert d.PLAN == d.base.PLAN and d.SAVES == d.base.SAVES


def test_added_parents():
    d.check_schedule(d.PLAN)
    with pytest.raises((ValueError, RuntimeError), match="overlap"):
        d.check_schedule([("A", 1943)])
    d.check_schedule([("A", 1944)])


def test_corrupt_checkpoint(tmp_path):
    (tmp_path/"Run").mkdir()
    (tmp_path/"Run/960000.pt").write_bytes(b"broken")
    with pytest.raises((ValueError, RuntimeError), match="Incorrect starting model"):
        d.read_parent(tmp_path, 960000)
