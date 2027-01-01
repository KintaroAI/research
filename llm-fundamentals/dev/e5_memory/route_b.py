"""F619 arm B. Frozen retrieval summaries."""
from e5_memory.routing import plugin


def create(work):
    return plugin("B")
