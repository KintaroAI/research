from aligned_run import summarize


def counts(raw_errors=2,changed_errors=1,bad=(8,9,10,11,12,13)):
    def row(n,passed):
        return dict(correct=[112-n,112,112],passed=passed)
    return [[[row(raw_errors,False),row(changed_errors,i*6+j not in bad)] for j in range(6)]
            for i in range(29)]


def test_half_is_inclusive_and_all_original_must_pass():
    s = summarize(counts(bad=range(48,54)))
    assert s["advance"]
    assert s["passes"]["Aligned"]==[48,120]
    assert s["errors"]=={"Raw":[96,252],"Aligned":[48,126]}
    assert not summarize(counts())["advance"]
    assert not summarize(counts(bad=range(48,55)))["advance"]


def test_no_errors_allowed_after_perfect_control():
    assert summarize(counts(0,0,()))["advance"]
    assert not summarize(counts(0,1,()))["advance"]
