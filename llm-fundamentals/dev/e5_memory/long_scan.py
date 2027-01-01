"""F618. Run the original F612 scan alongside systems using the short cache."""
from functools import lru_cache
import os
from pathlib import Path

from e5_memory.flat import Flat, Vectors


# Keep the 480-token cache separate from the single-entry short cache.
@lru_cache(maxsize=1)
def long_bank(path):
    return Vectors(Path(path))


def create(work):
    return Flat(long_bank(os.environ["E5_LONG"]))
