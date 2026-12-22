import numpy as np

from ongoing_train import prefixes,intervals,ARMS
from spread_inputs import feature


def test_complete_coverage_even_when_reading_inside_a_run():
    choices = np.repeat(np.arange(3),[4,16,4]).astype(np.uint8)
    chunks = list(intervals(choices,(0,38,41,46,57,61)))
    joined = np.concatenate([np.full(b-a,k) for a,b,k,_ in chunks])
    assert chunks[0][:3]==(0,1,0)
    assert [t for *_,t in chunks if t]==[38,41,46,57,61]
    assert [u for a,b,_,_ in chunks for u in range(a,b)]==list(range(24))
    np.testing.assert_array_equal(joined,choices)


def test_only_committed_keys_use_counts_and_future_cannot_change_prefix():
    clips = np.random.default_rng(325).normal(size=(118,64,4,4)).astype(np.float32)
    choices = np.r_[np.zeros(5),np.ones(76)].astype(np.uint8)
    include = np.ones(81,bool)
    include[5:36] = False
    times = (0,38,42,73,74,118)
    sums,counts = prefixes(clips,choices,include,times)
    assert counts.tolist()==[[0,0,0],[1,0,0],[5,0,0],[5,0,0],[5,1,0],[5,45,0]]
    np.testing.assert_array_equal(sums[1,0],feature(clips[None,6:30:4])[0])
    assert np.all(sums[2]==sums[3])
    clips[67:] *= -10.
    again,_ = prefixes(clips,choices,include,times[:-1]+(117,118))
    np.testing.assert_array_equal(again[:5],sums[:5])


def test_expected_three_methods():
    assert ARMS==("One","Wait24","Provisional")
