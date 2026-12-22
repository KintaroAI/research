"""Tasks 00289–00290. Learn a per-opening association, then condition a switch on it."""
from copy import deepcopy

import numpy as np

from band_data import CUTOFF
from confirm_model import Choice, decide


def brighter_right(strips):
    if strips.ndim != 3 or strips.shape[1:] != (2,64) or strips.dtype != np.uint8:
        raise ValueError("Expected a two-row grayscale edge")
    left, right = strips.reshape(len(strips),2,2,32).sum((1,3)).T
    if (left == right).any():
        raise ValueError("Ambiguous contrast in generated strip")
    return right > left


def preference(counts):
    """Does this opening's spare path tend to see the brighter side on the right?"""
    a, x, b, y = counts
    difference = y*a - x*b
    if min(a,b) < 32 or 5*abs(difference) < a*b:
        return None
    return difference > 0


class Router:
    def __init__(self, strips, enabled, saved=None, *, evaluate=False, wins=2):
        if wins not in (2,3):
            raise ValueError("Expected a two- or three-win shortcut")
        self.wins = wins
        self.right = brighter_right(strips).tolist()
        self.enabled = enabled
        self.evaluate = evaluate
        self.state = dict(counts={}, first={}) if saved is None else deepcopy(saved)

    def step(self, i, slot, current, streak, frozen, spare, threshold):
        """Called after the active forecast, with only this example's outcome and strip."""
        standard = decide(4,slot,current,streak,frozen,spare,threshold)
        counts = self.state["counts"].setdefault(slot, [0,0,0,0])
        first = self.state["first"]
        # Keep one bit per key. Every win in the current prefix must have
        # cue support. A mismatch rules out the shortcut for this streak.
        supported = streak == 0 or first.get(slot,False)
        first[slot] = False
        if not self.evaluate and i < CUTOFF:
            if not standard.probe:
                j = 0 if current == -1 else 2
                counts[j] += 1
                counts[j+1] += int(self.right[i])
            return standard
        direction = preference(counts)
        if not self.enabled or direction is None or not standard.streak:
            return standard
        supports_spare = self.right[i] == direction
        if supported and supports_spare == (current == -1):
            if standard.streak < self.wins:
                first[slot] = True
            elif standard.streak == self.wins:
                challenger = slot if current == -1 else -1
                return Choice(challenger,0,standard.probe,standard.learn)
        return standard


def follow(strips, enabled, saved, ids, match, frozen, spare, threshold, *, wins=2):
    """A fresh copy of all controller state for one held-out feedback condition."""
    active, streaks = dict(saved["active"]), dict(saved["streaks"])
    router = Router(strips,enabled and saved["rows"] >= CUTOFF,saved["band"],evaluate=True,wins=wins)
    route = np.full(len(match),-1,np.int8)
    for i in ids:
        s = int(match[i])
        if s >= 0:
            route[i] = active[s]
            result = router.step(i,s,active[s],streaks[s],frozen[i],spare[i],threshold)
            active[s],streaks[s] = result.after,result.streak
    return route
