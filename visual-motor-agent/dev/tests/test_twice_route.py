import pytest

from twice_route import decision


@pytest.mark.parametrize("previous,size,alone,near,far,expected",[
    (False,.99,False,5,1,(True,False)),
    (False,.8,True,1,3,(False,True)),
    (True,.8,True,1,3,(True,False)),
    (True,.8,True,1,2,(False,False)),
    (True,.8,False,1,3,(False,False))])
def test_release_and_next_bit(previous,size,alone,near,far,expected):
    assert decision(previous,size,.99,alone,near,far)==expected
