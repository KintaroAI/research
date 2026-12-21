"""Task 00234. Disjoint, fixed held-out text windows for frozen forecast comparisons."""
import numpy as np

from printed_baselines import predictions
from printed_read import HORIZONS, forecast_scores
from world.printed_world import DEFAULT_CORPUS, PrintedWorld, corpus

OPEN = (1001, 3001, 3002, 3003)


def windows(recording):
    """16 passages per recording and 8 origins per passage. Each page phase equally often."""
    if recording not in OPEN:
        raise ValueError("Use an open recording")
    # 64 non-overlapping passages, separated by unused text.
    starts = 1600 * (4 * np.arange(16) + OPEN.index(recording))
    # 37 is coprime with 64, and 384 is a multiple of 64.
    origins = 23 + (np.arange(128)*37 % 384)
    return starts, origins


class PrintedExam:
    def __init__(self, recording, cell, path=DEFAULT_CORPUS):
        starts, self.origins = windows(recording)
        world = PrintedWorld("val", cell, path)
        self.cell = world.cell
        self.frames = np.stack([world.episode(start) for start in starts])
        self.episodes = np.arange(128) // 8
        absolute = starts[self.episodes] + self.origins
        self.truth = world.codes[absolute[:, None] + np.array(HORIZONS)]
        self.baselines = predictions(corpus("train", path), world.codes[absolute, None], HORIZONS)

    def observed(self):
        """Only this array is presented to the model."""
        return self.frames[self.episodes[:, None], self.origins[:, None] + np.arange(-23, 1)]

    def score(self, images):
        return forecast_scores(images, self.frames[self.episodes, self.origins],
                               self.truth, self.origins, self.cell, self.baselines)
