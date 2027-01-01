"""F619 arm C. Frozen retrieval summaries."""
from e5_memory.routing import plugin


def create(work):
    return plugin("C")
