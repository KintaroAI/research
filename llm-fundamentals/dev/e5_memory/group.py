"""Memory-eval plugin for F613, Group partition."""
import os

from e5_memory.flat import cache
from e5_memory.tree import Tree


def create(work):
    return Tree(cache(os.environ["E5_CACHE"]), "Group")
