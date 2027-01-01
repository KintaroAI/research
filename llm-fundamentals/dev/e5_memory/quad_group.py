"""F616 memory-eval adapter for Group."""
from e5_memory.quads import system


def create(work):
    return system("Group")
