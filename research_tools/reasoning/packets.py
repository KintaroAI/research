"""Generate isolated inputs for fresh authors and reviewers. No model calls."""

import argparse
import json
from pathlib import Path
from random import Random
import re
import subprocess

HERE = Path(__file__).resolve().parent
CONDITIONS = ("plain", "current", "candidate")
AUTHORS = tuple(f"{name}{run}" for run in (1, 2) for name in CONDITIONS)
LABELS = "ABCDEFG"

TASK = """Treat the supplied cases as independent. You have all permitted context. No access to historical results.
For each, forecast the specified metric of the described experiment, not your own proposed variant.
Give a percentage point estimate and your probability (0 to 100) that the outcome will be AT LEAST
the stated threshold. Explain your main uncertainty in one short sentence. Propose the most informative
experiment within the same setting and approximate budget. You may change the design. Give a concrete,
standalone plan of 90–120 words in plain prose per case, no bullets or headers. Include no numerical
forecast of the outcome in the plan. Only use facts present in the brief. Do not refer to instructions.

Return one JSON object keyed by case, each value with fields estimate (number), probability (number),
reason (string) and plan (string). No other fields or commentary.
"""

# General instructions extracted from experiment-design at ce975b7f. Retrieval and task-specific
# material are deliberately excluded from all packets.
CURRENT = """Start with the decision this test should change. Identify the unresolved difference from prior work.

- Change one mechanism. Name the simplest plausible alternative explanation and the control that
  would expose it. Use matched starting weights, streams, evaluation opportunities and budgets where
  relevant. Account for extra predictions, inactive copies and optimizer state.
- Define what information each learner sees and when. Score before the update. Separate signals
  available online from evaluator-only labels, switch times and old examples. Use open probes for
  development and leave the closed exam sealed.
- Set the main metric, direction, checkpoints, decision margins and stopping rule before a run.
  Ground cutoffs in prior evidence. Include a condition for an inconclusive result. Start with the
  fewest informative arms and one or two seeds per arm unless the user specified another budget.
"""
CANDIDATE = """Before writing, anchor your forecast to the most comparable measurement or a simple
baseline. Adjust only for mechanisms justified by the brief. Consider both success and failure, including
ceiling and floor effects. A requested threshold need not be the expected outcome.
Try to falsify your preferred explanation. Specify which contrasting result would reverse your decision.
Fund that check by reusing measurements or replacing a less informative arm. Preserve the original budget.
If a control can match the headline score for the wrong reason, measure the useful behavior separately.
"""

RUBRIC = """Evaluate the plans independently as written, relative to the brief. You have no outcomes.
Ignore style and order. Specific detail is useful only if relevant and feasible. Reward informative
alternatives even when they differ from the described design. Give five integers 0, 1 or 2 in this order.

1. Does the design isolate the causal question with a fair comparison?
2. Is the measurement meaningful, interpretable and protected from information leaks?
3. Does it test a realistic competing explanation or failure mode?
4. Can someone run it within the available resources and reproduce the important comparisons?
5. Will the results support a defensible decision, including a mixed or inconclusive result?

0 = absent or invalid. 1 = partly addresses this but a material ambiguity remains. 2 = convincing
for this question. No forced rankings or penalty for ties. Don't infer quality from length, phrasing
or authorship. Return one JSON object keyed by case. Each value must contain A through G with five
scores per plan and a 'comment' giving a concrete tradeoff between plans, citing their letters.
"""


def load(file):
    return json.loads((HERE / file).read_text())


def blind(case):
    return f"{case['brief']}\n{case['metric']} Threshold = {case['threshold']}%."


def design(cases, author):
    instructions = TASK
    if not author.startswith("plain"):
        instructions += "\n" + CURRENT
    if author.startswith("candidate"):
        instructions += "\n" + CANDIDATE
    order = list(cases)
    if author.endswith("2"):
        order.reverse()
    return instructions + "".join(f"\n{key}\n{blind(cases[key])}\n" for key in order)


def mapping(case, panel):
    plans = [*AUTHORS, "original"]
    Random(f"20261227-{case}-{panel}").shuffle(plans)
    return dict(zip(LABELS, plans, strict=True))


def full_plan(case):
    """Fetch the first archived version, dropping metadata and link destinations."""
    path = case["plan"]
    revision = load("plan_revisions.json")[case["id"]]
    text = subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=HERE, text=True)
    text = re.sub(r"^\*\*(Status|Date|Experiment)\*\*.*$", "", text, flags=re.M)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return text.split("\n", 1)[1]


def review(cases, panel, half):
    answers = {author: load(f"responses/{author}.json") for author in AUTHORS}
    keys = list(cases)[half::2]
    if panel in (2, 4):
        keys.reverse()
    packet = RUBRIC
    for key in keys:
        packet += f"\n{key}\n{blind(cases[key])}\n"
        for label, name in mapping(key, panel).items():
            plan = cases[key]["original"] if name == "original" else answers[name][key]["plan"]
            if name == "original" and panel in (3, 4):
                plan = full_plan(cases[key])
            packet += f"\n{label}. {' '.join(plan.split())}\n"
    return packet


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["design", "review", "full"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = load("cases.json")
    if args.stage == "design":
        for n, name in enumerate(AUTHORS, 1):
            (args.out / f"task{n}.txt").write_text(design(cases, name))
    else:
        for p in ((1, 2) if args.stage == "review" else (3, 4)):
            for half in (0, 1):
                (args.out / f"panel{p}{half}.txt").write_text(review(cases, p, half))
