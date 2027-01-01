"""Original open F610 measurements. Write checks only in the separate destination."""
from pathlib import Path
import os

DEFAULT = Path.home()/"data/research/llm-fundamentals/exp_00610/001_pickup"


def measurements():
    root = Path(os.environ.get("MEMORY_RESULTS", DEFAULT)).expanduser().resolve()
    if not all((root/mode/"docs.jsonl").is_file() for mode in ("pilot","run")):
        raise FileNotFoundError("Set MEMORY_RESULTS to the F610 folder containing pilot/ and run/")
    return root
