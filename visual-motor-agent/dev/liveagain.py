"""Task 00388. Change only the movie in the unannounced competition."""
import sys

from livefive import ARMS, FULL, MEDIA_RULE, Router, SAVES, STRIDE, load_weights, main

SEED = 321
FRAMES = "44aae58d9bd8e84b58a8c759b9f23c09e5001bb7623a4a578c44803e8b7c390e"


def audit(out, vision, discs, prior, workers, replay, number):
    import livefive_check
    livefive_check.audit(out, vision, discs, prior, workers, replay, number, seed=321)


if __name__ == "__main__":
    main(sys.modules[__name__], 373)
