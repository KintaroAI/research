"""Additional blind-to-authorship review of what each archived comparison revealed."""
import json
from pathlib import Path
from random import Random
import subprocess
import sys

from research_tools.critique.packets import load

TASK = """Compare two proposed diagnostic checks against the historical report for each of eight cases.
You have their measured results, not just their expected value. Judge independently. The existing
gates are binding and were not changed. Count as 'qualifies' only if the specified contrast actually
reveals a consequential new limit or dependency missing from the report. New numbers, confirmation of
a known effect or a check that merely could have uncovered a problem are insufficient. Use 'changes'
if a scientific decision actually reverses, 'confirms' for fresh supporting evidence, 'covered' for
comparisons already reported or directly tabulated, 'unresolved' for uninformative or unavailable
contrasts. Return JSON keyed P1 through P8 with X and Y classifications and a short 'why' explaining
both. No other sources. In the numbers, optical loss pairs are lost/count. C26 and C30 pairs follow
the specified order in the measured results. Only consider the particular claim under test."""


def labels(key, panel):
    arms = ["solo", "assisted"]
    Random("check-" + key).shuffle(arms)
    if panel == 2:
        arms.reverse()
    return dict(zip("XY", arms, strict=True))


def render(panel):
    cases = load("cases")
    results = load("MEASUREMENTS")
    parts = [TASK]
    for key in (cases if panel == 1 else reversed(cases)):
        case = cases[key]
        report = subprocess.check_output(["git", "show", "445bf10a:" + case["report"]], text=True)
        parts.append(f"=== {key} ===\n" + report)
        data = json.dumps(results[case["id"]])
        for name, arm in labels(key, panel).items():
            data = data.replace(f'"{arm}":', f'"{name}":')
            parts.append(name + ". " + load(arm + ("1" if int(key[1:]) <= 4 else "2"))[key])
        parts.append(json.dumps(json.loads(data), sort_keys=True))
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    for p in (1, 2):
        (Path(sys.argv[1]) / f"read{p}.txt").write_text(render(p))
