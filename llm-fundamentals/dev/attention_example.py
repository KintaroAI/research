"""An intentionally exhaustive block-mean selector for attention_replay.py."""
import numpy as np


def select(q, memory, beam):
    # Individual bytes in the chosen historical blocks get exact KV reads.
    # The evaluator automatically appends the exact local neighborhood.
    width = memory.leaf
    starts = np.arange(0, memory.cut, width)
    scores = memory.keys(starts, width) @ q
    chosen = set(starts[np.argsort(-scores, kind='stable')[:beam]])
    cells = []
    for start in starts:
        if start in chosen:
            cells.extend((i, 1) for i in range(start, start+width))
        else:
            cells.append((start, width))
    return cells
