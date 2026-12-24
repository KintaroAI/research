"""Fixed training and frozen-test checkpoints for cursor tasks 00423–00425."""
from cursor_train import SAVES

SWITCH = (0, 1, 2, 4, 8, 16, 32, 500)
PRACTICE = (0, 32, 100, 500, 2000, 6000, 12000)
LONG = tuple(sorted({*SAVES, *(100000+x for x in SWITCH), *(300000+x for x in PRACTICE)}))
SCHEDULE = {
    408: {arm: tuple(100000+x for x in SWITCH) for arm in ("Mixed", "Fresh")},
    409: {"Initial": PRACTICE, "Return": tuple(300000+x for x in PRACTICE)},
    410: {arm: LONG for arm in ("Ordinary", "Slow", "Random", "Thirty")},
}
STEPS = {408: (100001, 100006, 100032, 100500),
         409: (300501, 300506, 312000),
         410: (1, 6, 100001, 200001, 300001, 312000)}
AUDIT = {n: tuple(sorted({k for t in ticks for k in (t-1, t)})) for n, ticks in STEPS.items()}
RESUME = {408: 100000, 409: 300500, 410: 0}
PARENT = "07dccd975c7a1d2328ec39fdc1c1c45fb15942c19df6cad8679e664936b002e9"
