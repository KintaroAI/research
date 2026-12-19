"""Schedules for task 00210. Each saved pair straddles a change of world."""
BLOCKS = dict(Return=2000, Feedback=2000, B100=100, B250=250, B500=500, B1000=1000)
EARLY = (160000, 200000, 240000)
LATE = (920000, 960000, 1000000)
LENGTH = LATE[-1] // 2
HALVES = (1000, 2000, 3000, 4000, 7000)
FEEDBACK = (3000, 7000)  # consolidation half-life, additional fast decay half-life


def cycles(arm):
    if arm not in BLOCKS:
        raise ValueError(arm)
    if arm == "Return":
        return EARLY + (480000, 720000) + LATE
    return EARLY


def halves(arm):
    if arm not in BLOCKS:
        raise ValueError(arm)
    return (FEEDBACK[0],) if arm == "Feedback" else HALVES


def views(arm):
    return ("Live", *(f"H{h}" for h in halves(arm)))
