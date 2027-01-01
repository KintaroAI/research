"""F616 memory-eval adapter for Time."""
from e5_memory.quads import system


def create(work):
    return system("Time")
