"""Task 00287. Require repeated evidence before changing the next prediction path."""
from typing import NamedTuple

import numpy as np

from hidden_model import revise


REQUIRED = {"One":1, "Two":2}


class Choice(NamedTuple):
    after: int
    streak: int
    probe: bool
    learn: int


def decide(required, slot, current, streak, frozen, spare, threshold):
    """Credit the observation immediately, but delay changing the stored choice."""
    if required not in (1,2,3,4) or not 0 <= streak < required:
        raise ValueError("Invalid confirmation state")
    instant = revise(slot,current,frozen,spare,threshold)
    if instant.after == current:
        return Choice(current,0,instant.probe,instant.learn)
    if streak+1 == required:
        return Choice(instant.after,0,True,instant.learn)
    return Choice(current,streak+1,True,instant.learn)


def follow(order, match, active, streaks, frozen, spare, threshold, required):
    """Consume outcomes only after committing the selected forecast."""
    path, wins = dict(active), dict(streaks)
    route = np.full(len(match),-1,dtype=np.int8)
    for i in order:
        s = int(match[i])
        if s >= 0:
            route[i] = path[s]
            choice = decide(required,s,path[s],wins[s],frozen[i],spare[i],threshold)
            path[s], wins[s] = choice.after, choice.streak
    return route
