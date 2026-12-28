"""F140. Reuse F139's paired continuations with one extra check on skipped calls."""
from pathlib import Path
import sys

from sparse_return import main


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), second=True)
