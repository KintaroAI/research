"""F541. Recount with higher precision for the independent normalization alone."""
from pathlib import Path
import sys
import numpy as np
import audit541


def precise(logits):
    # Repeated logaddexp lost precision before evaluating a small free mass.
    # Normalize once in extended precision without changing audit tolerances.
    assert np.finfo(np.longdouble).eps < np.finfo(np.float64).eps
    raw = np.exp(logits.astype(np.longdouble))
    return np.asarray(raw/raw.sum(1,keepdims=True),dtype=np.float64)


if __name__=='__main__':
    audit541.softmax = precise
    audit541.main(*map(Path,sys.argv[1:]))
