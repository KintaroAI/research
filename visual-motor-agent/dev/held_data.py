"""Task 00240. Repeat a complete 16-character page for seven ticks, including onset."""
import numpy as np

import folio_data as F
from world.printed_world import corpus as read_corpus

HOLD = 7
ARM = "Hold7"


def episodes(path):
    """Only observation history resets at an episode cut. The clock never resets."""
    codes = read_corpus("train", path)
    count = (F.SAVES[-1]+HOLD-1)//HOLD
    if F.OFFSET + 16*count > len(codes) or F.SAVES[-1] % F.EPISODE:
        raise ValueError("Expected full episodes within the training split")
    pages = F.pages(codes[F.OFFSET:F.OFFSET+16*count])
    for start in range(0, F.SAVES[-1], F.EPISODE):
        yield pages[(start+np.arange(F.EPISODE))//HOLD]


def exam(corpus):
    """Age zero is the first tick of the current page. Only the past enters history."""
    ref = F.exam("Page", corpus)
    before = ref["history"][:, -5:]
    after = ref["future"][:, :2]
    age = np.arange(HOLD)[:, None]
    past = (age+np.arange(-23, 1))//HOLD + 4
    upcoming = (age+np.arange(1, 9))//HOLD
    history = np.stack([before[:, order] for order in past])
    sequence = np.concatenate((before[:, -1:], after), axis=1)
    future = np.stack([sequence[:, order] for order in upcoming])
    return dict(history=np.ascontiguousarray(history), future=np.ascontiguousarray(future),
                truth=ref["truth"][:, 0].copy(), starts=ref["starts"], last=ref["last"],
                recordings=ref["recordings"])
