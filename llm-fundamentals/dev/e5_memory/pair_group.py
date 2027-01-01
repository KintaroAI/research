"""Memory-eval adapter for F614's Group pairs."""
import os

from e5_memory.flat import cache
from e5_memory.pairs import Pairs


def create(work):
    return Pairs(cache(os.environ["E5_CACHE"]), "Group")
