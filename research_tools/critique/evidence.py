"""Read only the pinned open measurements. Use a local temporary copy for repeated reads."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from research_tools.critique.packets import load


def stage(source, scratch):
    for code, entries in load("inputs").items():
        folder = scratch / code
        folder.mkdir()
        for relative, expected in entries.items():
            data = (source / relative).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Input mismatch for {relative}")
            (folder / Path(relative).name).write_bytes(data)


def analyze(root):
    from research_tools.critique import columns, language, sorting, vision
    results = {}
    for topic in (columns, language, sorting, vision):
        results.update(topic.analyze(root))
    if set(results) != {item['id'] for item in load("cases").values()}:
        raise ValueError("Missing case")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("~/data/research").expanduser())
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        stage(args.data, Path(tmp))
        print(json.dumps(analyze(Path(tmp)), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
