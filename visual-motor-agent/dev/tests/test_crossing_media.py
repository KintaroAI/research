"""Task 00297. The viewer sees outcomes only after both forecasts appear."""
import numpy as np
import pytest

import crossing_media as M


def history():
    base = np.zeros(64,np.uint8)
    base[16:] = 1
    burst = np.zeros_like(base)
    burst[8:11] = 1
    burst[31:33] = 1
    actual = base^burst
    boards = [np.arange(16,dtype=np.uint8)]
    for t in actual[:-1]:
        boards.append(M.cross_data.substitute(boards[-1],1) if t else np.roll(boards[-1],1))
    boards = np.array(boards)
    choices = np.stack((np.roll(boards,1,axis=1),M.cross_data.substitute(boards,1)),axis=1)
    # A forecast can miss one letter even on the right rule.
    choices[0,0,0] = choices[0,0,1]
    cue = np.zeros_like(base)
    route = np.zeros((len(M.NAMES),len(base)),np.uint8)
    route[M.NAMES.index("Informed")] = actual
    return (boards,M.cross_data.render(choices),cue,np.arange(len(base)),base,burst,actual,route)


def test_stream_checks_chaining_and_counts_actual_missed_letters():
    args = history()
    s = M.stream(*args)
    assert (s.start,s.end,s.stop)==(8,11,39)
    np.testing.assert_array_equal(s.truth[:-1],s.observed[1:])
    assert s.counts[M.PROV,0]==0 and s.counts[M.PROV,1]==1
    assert s.counts[-1,-1]==1
    assert s.counts[M.PROV,-1]>1
    args[0][12] = args[0][11]
    with pytest.raises(AssertionError):
        M.stream(*args)


def test_next_board_and_actual_action_remain_hidden_until_reveal():
    s = M.stream(*history())
    i = s.end
    before = M.event(s,i,False).image
    after = M.event(s,i,True).image
    for j,expected in enumerate((s.observed[i],*s.models[i],s.truth[i])):
        x = 2*(135+230*j)
        shown = np.asarray(after.crop((x-128,252,x+128,508)))
        np.testing.assert_array_equal(shown[2::4,2::4,0],expected)
    s.burst[i] ^= 1
    s.actual[i] ^= 1
    s.truth[i] = 255
    s.route[:,i+1:] = 1
    s.counts[:,i+1:] += 51
    assert before.tobytes()==M.event(s,i,False).image.tobytes()
    assert after.tobytes()!=M.event(s,i,True).image.tobytes()


def test_playback_starts_at_zero_and_keeps_all_intervening_actions(monkeypatch):
    s = M.stream(*history())
    monkeypatch.setattr(M,"event",lambda s,i,reveal: (i,reveal))
    monkeypatch.setattr(M,"decision",lambda *a: None)
    monkeypatch.setattr(M,"comparison",lambda *a: None)
    scenes = list(M.scenes(s,None))
    assert [p for p,_ in scenes[:-2]]==[(i,b) for i in range(39) for b in (False,True)]
    assert sum(n for _,n in scenes)<=55*M.FPS
