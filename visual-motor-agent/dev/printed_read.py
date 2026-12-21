"""Task 00234. Evaluation only. Locate and read the cell due at each target tick."""
import numpy as np

from world.printed_world import ALPHABET, BACKGROUND, BLANK, SIZE, glyphs
from world.printed_glyphs import INK

WHITESPACE = [ALPHABET.index(ch) for ch in " \n"]
HORIZONS = (1, 2, 4, 8, 16, 32)


def read(frames, ticks, cell):
    """Nearest full template, including blank. Reject ambiguous ties."""
    letters = glyphs(cell)
    frames, ticks = np.asarray(frames), np.asarray(ticks)
    if (frames.dtype != np.uint8 or frames.shape != (len(frames), SIZE, SIZE)
            or ticks.shape != (len(frames),) or ticks.dtype.kind not in "iu" or (ticks < 0).any()):
        raise ValueError("Expected one zero-based tick per uint8 frame")
    side = SIZE // cell
    rows, cols = np.divmod(ticks % side**2, side)
    cells = frames.reshape(-1, side, cell, side, cell)[np.arange(len(frames)), rows, :, cols, :]
    x = cells.reshape(len(frames), cell**2).astype(np.float64)
    paper = np.full((1, cell, cell), BACKGROUND, dtype=np.uint8)
    y = np.concatenate((letters, paper)).reshape(BLANK+1, -1).astype(np.float64)
    distances = (x*x).sum(1)[:, None] + (y*y).sum(1) - 2 * (x @ y.T)
    nearest = distances.min(1)
    ids = distances.argmin(1)
    ids[(distances == nearest[:, None]).sum(1) > 1] = BLANK
    clear = (ids != BLANK) & (nearest <= (0.20 * (INK-BACKGROUND) * cell)**2)
    return ids, clear


def counts(truth, answers, clear=None):
    """Integer denominators, so samples with no non-whitespace targets are safe."""
    truth, answers = np.asarray(truth), np.asarray(answers)
    if truth.ndim != 1 or answers.shape != truth.shape or not np.all((0 <= truth) & (truth < BLANK)):
        raise ValueError("Expected one answer per character")
    hit = truth == answers
    other = ~np.isin(truth, WHITESPACE)
    result = dict(total=len(truth), correct=int(hit.sum()), blank=int((answers == BLANK).sum()),
                  nonspace=int(other.sum()), nonspace_correct=int((other & hit).sum()))
    if clear is not None:
        result.update(clear=int(clear.sum()), clear_correct=int((hit & clear).sum()))
    return result


def forecast_scores(images, last_frames, truth, origins, cell, baselines):
    """Score a real rollout and the same targets with three no-learning controls.

    'images' contains all 32 predicted frames. Origins are zero-based episode
    ticks of the last observation. Truth is [N,6] at the six forecast horizons.
    """
    n = len(truth)
    if (truth.shape != (n, len(HORIZONS)) or origins.shape != (n,)
            or images.shape != (n, 32, SIZE, SIZE) or last_frames.shape != (n, SIZE, SIZE)
            or set(baselines) != {"frequency", "bigram"}
            or any(x.shape != truth.shape for x in baselines.values())):
        raise ValueError("Expected corresponding 32-frame forecasts, targets and controls")
    result = {}
    for j, h in enumerate(HORIZONS):
        ticks = origins + h
        target = truth[:, j]
        guess, clear = read(images[:, h-1], ticks, cell)
        copied, _ = read(last_frames, ticks, cell)
        same_page = ticks // (SIZE//cell)**2 == origins // (SIZE//cell)**2
        # New cells on the current page must be blank right up to their reveal.
        if np.any(same_page & (copied != BLANK)):
            raise ValueError("Target visible in conditioning page")
        answers = dict(model=guess, copy=copied, **{k: v[:, j] for k, v in baselines.items()})
        groups = dict(all=np.ones(n, bool), new=(copied != target), same_page=same_page,
                      crossed_page=~same_page)
        result[h] = {g: {k: counts(target[m], a[m], clear[m] if k == "model" else None)
                         for k, a in answers.items()} for g, m in groups.items()}
    return result
