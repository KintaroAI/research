"""Task 00393. Random writers with fast or slow allocation on identical movies."""
import argparse
from pathlib import Path
import sys

import numpy as np

import livefive
from livefive import FRAMES, FULL, SAVES, SEED, STRIDE, load_weights
from priming_audit import require

ARMS = ("Shuffle", "Hold")
MEDIA_RULE = "Shuffle draws every 16 ticks. Hold draws every 256 ticks. Both use the same random sequence."


class Router:
    def __init__(self, arm):
        self.group = {"Shuffle":1, "Hold":16}[arm]
        self.rng = np.random.Generator(np.random.PCG64(393))
        self.turn = 0
        self.previous = None

    def observe(self, costs):
        require(costs.shape == (5, 2) and np.isfinite(costs).all(), "Invalid forecast errors")
        proposal = int(self.rng.integers(5))
        if self.turn % self.group == 0:
            self.previous = proposal
        self.turn += 1
        return self.previous

    def write(self):
        return self.previous


def decisions(arm, costs, stride, length):
    seq = np.random.default_rng(393).integers(5, size=len(costs)).astype(np.uint8)
    if arm == "Hold":
        seq = seq[(np.arange(len(seq))//16)*16]
    else:
        require(arm == "Shuffle", "Unexpected policy")
    return seq, np.repeat(seq, stride)[:length-31]


def audit(out, vision, discs, prior, workers, replay, number):
    import livefive_check
    livefive_check.audit(out, vision, discs, prior, workers, replay, number,
                         arms=("Shuffle", "Hold"), policy=decisions)


def media():
    """Use the live renderer with an introduction specific to random assignment."""
    import imageio_ffmpeg
    import livefive_media as m
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "vision", "discs", "prior"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args(sys.argv[2:])
    out = args.out
    d = m.read(out, args.prior, sys.modules[__name__], 378)
    pages = m.overview(d), m.accuracy(d), m.specialists(d)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    m.chart(pages, out/"images"/"accuracy.png")
    fps = 24
    options = ["-vf", f"scale={m.SIZE[0]}:{m.SIZE[1]}:flags=bicubic", "-filter_threads", "2",
               "-crf", "13", "-preset", "veryfast", "-threads", "2", "-movflags", "+faststart"]
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), pages[0].image.size,
                                       fps=fps, codec="libx264", quality=None, output_params=options)
    video.send(None)
    try:
        for i, (page, hold) in enumerate(m.scenes(d, pages, fps)):
            if i == 0:
                page.box(15, 440, 945, 484, page.image.getpixel((0, 0)))
                page.text(28, 464, "The training schedule ignores prediction errors. A colored square marks who learns now.", 16)
            frame = page.image.tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["media"]:
        media()
    else:
        livefive.main(sys.modules[__name__], 378)
