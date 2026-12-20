"""Task 00220. Recount every raw detector reading and selector from both stages."""
import argparse
from pathlib import Path

from recruit_recount import BRANCH, TESTS, check


MASK = "e76d6996df50804553f1cede2d3afb16e850b4b9f4a191a2a0dcf196e0553657"


def recount(out, mixed, control):
    rules = ("Base", "Known") if control else ("Base", "Known", "Plain", "Novel")
    runs = {f"{rule}_s{seed}": (rule, seed, BRANCH if rule == "Base" else TESTS)
            for rule in rules for seed in (1, 2)}
    filename = "skills_control.json" if control else "skills.json"
    n = check(out, mixed, runs=runs, mask=MASK, filename=filename)
    if n != (216 if control else 600):
        raise ValueError("Unexpected number of readings")
    return n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "mixed"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--control-only", action="store_true")
    args = parser.parse_args()
    n = recount(args.out, args.mixed, args.control_only)
    print(f"Recounted {n} frozen records at +8, +16 and +32.")
