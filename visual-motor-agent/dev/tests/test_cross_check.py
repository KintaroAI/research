import numpy as np
import pytest
import cross_check as audit
import cross_data as data


def test_letter_histories():
    for kind in ("A","D"):
        ref=data.exam(kind)
        x,y,current,shifted,other=audit.letters(kind)
        np.testing.assert_array_equal(x,ref["history"])
        np.testing.assert_array_equal(y,ref["future"])
        np.testing.assert_array_equal(current,x[0,:,-1])
        np.testing.assert_array_equal(shifted,y[0,:,6])
        np.testing.assert_array_equal(other,data.exam("D" if kind=="A" else "A")["future"][0,:,6])


def test_pairs_exclude_matching_answers():
    truths={k:audit.letters(k)[1][:,:,6] for k in ("A","D")}
    eq=truths["A"]==truths["D"]
    fixed={"A":{0:(np.ones_like(eq),np.ones_like(eq))},"D":{0:(eq,eq)}}
    result=audit.paired(fixed,truths,0)
    assert 0<result["all"]["both"]<result["all"]["total"]
    assert result["disagree"]["both"]==0
    assert result["all"]["both"]+result["disagree"]["total"]==result["all"]["total"]


@pytest.mark.parametrize("other",["D","Discs"])
def test_schedule_and_sources(other):
    assert audit.STEPS==data.MIXED
    for solo in (True,False):
        assert audit.inputs(other,solo)==data.schedule(other,solo)
    for k,i in (("A",204),("D",12)):
        series=audit.pages(k,data.grid(k,i))
        expected=audit.C.pixels(series[(np.arange(500)//7)%16])
        np.testing.assert_array_equal(expected,data.frames(k,i,None))
