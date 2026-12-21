"""Task 00234. Evaluation-only character-count baselines for the printed world."""
import numpy as np

from world.printed_glyphs import ALPHABET


def predictions(train, context, horizons=(1, 2, 4, 8, 16, 32)):
    """Predict ALPHABET indices at each requested offset from the last observed ID.

    train is the one-dimensional training split. context has shape [N, K]
    with K >= 1. Each result has shape [N, len(horizons)]. The bigram model
    marginalizes over intermediate characters without observing future IDs.
    """
    train, context, horizons = map(np.asarray, (train, context, horizons))
    size = len(ALPHABET)
    if train.ndim != 1 or not train.size or context.ndim != 2 or not context.shape[1]:
        raise ValueError("Expected nonempty training text and at least one context column")
    for ids in (train, context):
        if ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= size).any():
            raise ValueError("Expected integer ALPHABET indices")
    if (horizons.ndim != 1 or not horizons.size or horizons.dtype.kind not in "iu"
            or (horizons < 1).any()):
        raise ValueError("Expected positive integer horizons")

    train = train.astype(np.intp, copy=False)  # Widen byte IDs before encoding pairs.
    frequency = np.bincount(train, minlength=size) / train.size
    pairs = train[:-1]*size + train[1:]
    counts = np.bincount(pairs, minlength=size*size).reshape(size, size)
    totals = counts.sum(axis=1, keepdims=True)
    transition = np.broadcast_to(frequency, counts.shape).copy()
    np.divide(counts, totals, where=totals > 0, out=transition)

    # Row i of P**h gives the full h-step distribution from character i.
    # argmax takes the smallest alphabet index on ties.
    choices = np.column_stack([np.linalg.matrix_power(transition, int(h)).argmax(axis=1) for h in horizons])
    return dict(frequency=np.full((len(context), len(horizons)), frequency.argmax(), dtype=np.intp),
                bigram=choices[context[:, -1]])
