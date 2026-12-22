import numpy as np
import pytest

import cohere_media as M


def test_source_covers_all_63_frames_of_the_block():
    assert M.source(62)=="Court + shuffle"
    assert M.source(63)==M.source(256)=="Shuffle"
    assert M.source(257)==M.source(318)=="Shuffle + F"
    assert M.source(319)=="F"


def test_zero_margin_passes_only_at_block_end():
    a,p = np.full((2,90),-1.)
    a[[43,75]] = [.9,.95]
    p[[43,75]] = [.95,.95]
    reject,approve = np.zeros((2,90),bool)
    reject[43],approve[75] = True,True
    assert M.decisions(a,p,reject,approve)=={44:(.9,.95,False),76:(.95,.95,True)}
    reject[75] = True
    with pytest.raises(AssertionError):
        M.decisions(a,p,reject,approve)


def test_short_or_overlapping_blocks_are_invalid():
    a,p = np.full((2,70),-1.)
    a[[31,62]],p[[31,62]] = .89,.93
    with pytest.raises(ValueError):
        M.decisions(a,p,a<p,np.zeros(70,bool))
