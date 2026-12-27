"""Render the fixed, isolated author and reviewer packets from the repository root."""

import argparse
import json
from pathlib import Path
from random import Random
import re
import subprocess

HERE = Path(__file__).resolve().parent
ARMS = ("original", "solo", "assisted")
ROLES = (*ARMS, "critic")
LETTERS = "ABC"

COMMON = """Treat each plan independently. You have all permitted context. Outcomes are hidden.
Use only this packet. Do not access other files or tools for research. Answer as one JSON object
with exactly the given P keys. No other text. Each value is a single paragraph string in plain
English. Use 50 to 75 words per case. No self-reference, headings, labels, author or process clues.
Keep every safeguard, stopping rule, budget, probe and primary decision. Always distinguish online
from evaluator-only data. Avoid counting correlated observations as independent confirmations.
"""
EDIT = """For each plan write one precise decision instruction for the researcher.
Choose ONE useful additional check against the strongest competing explanation, using arithmetic
on already specified measurements only. No extra inference, training, streams, probes or tuning.
Specify the contrast, rows, and result that would change the interpretation versus leave it intact.
Keep all primary gates. Prefer a consequential distinction over extra detail. If none is defensible,
state the existing decision as written. Write as a natural part of the plan, no preamble."""
JOBS = {
    "original": """Prepare one precise decision instruction per full plan as a researcher about to run it.
Restate the key original contrast, interpretation and safeguards faithfully, using only what is already
in the plan. Preserve its actual commitments. Do not introduce new criteria, analyses or claims.
Write as a natural part of the plan, no preamble.""",
    "solo": EDIT,
    "critic": """Independently audit each proposed experiment. Identify the single most consequential
unresolved threat to its scientific interpretation. State which reported measurements could expose
it at no extra cost and what inference is at stake. Be specific about what the plan already covers.
If no material issue remains, explain why. No changes to the original hypothesis or gates.""",
    "assisted": EDIT + """
An independent concern follows each plan. Evaluate it critically. Use it only if warranted.""",
}
REVIEW = """Judge each case independently. You have all permitted context and no outcomes. Read
the full plan and the three anonymous alternatives for how to interpret it. Each option is applied
to the SAME full protocol. All original gates remain binding. A memo need not restate them.
Prefer a material improvement in the defensibility of the scientific decision, not extra analysis
by itself. Allow ties when equivalent. Penalize unchecked assumptions, unverifiable data needs,
lost safeguards, overclaims, redundant complexity and added model cost. Arithmetic on measurements
in the plan is allowed. No other trials, probes, model inference, training, tuning or online labels.
Ignore style and origin. Flag a material violation only for an actual breach or impossible requirement.
Return one JSON object keyed by P code. Each value has 'ranks' (three integers in A,B,C order,
1 best, equal ranks for ties, consecutive distinct ranks), 'violations' (list of flagged letters,
empty if none), and 'reason' (brief string naming decisive differences by letter including why any
violations matter). No tools for research or other context."""


def load(name):
    return json.loads((HERE / (name + ".json")).read_text())


def plan(case):
    text = subprocess.check_output(["git", "show", case["revision"] + ":" + case["plan"]],
                                   cwd=HERE, text=True)
    text = re.sub(r"^\*\*(?:Status|Date|Experiment|2026-).*?$", "", text, flags=re.M)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"^# (?:Task )?\d+ · ", "# ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def mapping(key, panel):
    arms = list(ARMS)
    Random("blind-2712-" + key).shuffle(arms)
    i = panel - 1
    return dict(zip(LETTERS, arms[i:] + arms[:i], strict=True))


def keys(batch):
    return list(load("cases"))[4 * (batch - 1):4 * batch]


def render(role, batch):
    cases = load("cases")
    order = keys(batch)
    panel = int(role[-1]) if role.startswith("judge") else 0
    if panel == 2:
        order.reverse()
    elif panel == 3:
        order = order[2:] + order[:2]
    header = REVIEW if panel else COMMON + JOBS[role]
    blocks = [header]
    for key in order:
        blocks.append(f"=== {key} ===\n" + plan(cases[key]))
        if role == "assisted":
            blocks.append("Concern: " + load(f"critic{batch}")[key])
        if panel:
            for label, arm in mapping(key, panel).items():
                blocks.append(label + ". " + load(f"{arm}{batch}")[key])
    return "\n\n".join(blocks) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["first", "edit", "review"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    groups = {"first": ["original", "solo", "critic"], "edit": ["assisted"],
              "review": ["judge1", "judge2", "judge3"]}
    for role in groups[args.stage]:
        for batch in (1, 2):
            (args.out / f"{role}{batch}.txt").write_text(render(role, batch))
