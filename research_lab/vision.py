"""Read the open V450/V451 paired-frame test. This cannot qualify a different task."""

import hashlib
import json
from pathlib import Path
import re

from .preflight import Requirement, assess

GROUPS = {"moved": 562, "blocked": 590, "miss": 288}
VISION = {
    "V450": "5db57aa4c731c8bf7db6a93585030034440410de81ac121895edc0942be2014e",
    "V451": "cd2fddedf0d075fe15c4a32ecaf30372d21817398f62ea8c8ef524b8605bae98",
}


def count(n, total):
    if type(n) is not int or not 0 <= n <= total:
        raise ValueError(f"invalid count {n} for {total}")
    return n


def paired(summary, expected_vision):
    """Stricter lab proposal. Apply the 99% floor separately within each stratum."""
    if not re.fullmatch('[a-f0-9]{64}', expected_vision) or summary["vision"] != expected_vision:
        raise ValueError("wrong encoder/decoder checkpoint")
    rules, observations = [], {}

    def add(key, correct, n):
        reason = "Both frames must preserve the command and all 36 tiles."
        rules.append(Requirement("exact pair", key, ">=", .99, n, reason))
        observations["exact pair", key] = (correct/n, n)

    for alignment in ("aligned", "shifted"):
        data = summary[alignment]
        first = count(data["first"], 1440)
        total = 0
        for group, required in GROUPS.items():
            good, n = data[group]
            if type(n) is not int or n != required:
                raise ValueError(f"wrong {alignment} {group} probe population")
            total += count(good, n)
            add(f"{alignment}/{group}", good, n)
        commands = data["by_command"]
        if len(commands) != 5 or sum(count(c, 288) for c in commands) != first or total != first:
            raise ValueError(f"inconsistent {alignment} pair counts")
        for command, good in zip("UDLRC", commands):
            add(f"{alignment}/{command}", good, 288)
        add(alignment, first, 1440)
    result = assess("Can this codec preserve the first command/result pair on V450?", rules, observations)
    return dict(result, vision=expected_vision)


def read(path, expected_vision):
    data = Path(path).read_bytes()
    return dict(paired(json.loads(data), expected_vision),
                evidence_sha256=hashlib.sha256(data).hexdigest())


def regression(data):
    for name, expected in VISION.items():
        path = data / "visual-motor-agent" / f"exp_{int(name[1:]):05d}" / "summary.json"
        report = read(path, expected)
        if report["passed"] != (name == "V451"):
            raise ValueError(f"{name} regression failed")
        yield name, report
