# Replaying the evaluation

Use the [study plan](PLAN.md) and [case records](cases.json) to inspect the historical questions.
Each record gives a source plan and report relative to the repository root, the forecast metric,
threshold rationale, numerator, denominator and a brief description of the observed evidence.
`original` is a short reconstruction of the planned procedure. The first two panels saw this synopsis
alongside the common case brief and metric. The follow-up panels saw the full plan in its place.

## Recompute from saved answers

From the repository root run

```sh
python3 -m research_tools.reasoning.score
python3 -m unittest research_tools.test_reasoning
```

The first command prints the [score tables](SCORES.md) to standard output. The second checks them
against the recorded inputs and verifies the separation of briefs and answers. Neither command calls
a model, touches a training checkpoint or needs the NAS. Use the retained text to audit a score.
For example, to identify the letters on the review forms for K01, run

```sh
python3 - <<'PY'
from research_tools.reasoning.packets import mapping
for panel in (1, 2):
    print(panel, mapping("K01", panel))
PY
```

Each case appears once in each panel. Files ending in 0 contain K01, K03, … and files ending in 1
contain K02, K04, …. Each contains a comment comparing designs and five scores for each letter in
the order in [the reviewer instructions](packets.py).

## Reconstruct the inputs

```sh
scratch=$(mktemp -d)
python3 -m research_tools.reasoning.packets design "$scratch"
python3 -m research_tools.reasoning.packets review "$scratch"
python3 -m research_tools.reasoning.packets full "$scratch"
```

The order of author packets is plain, current and candidate for the first pass, then those same
three conditions in reverse **case** order for the second pass. Each author saw exactly one packet
and was asked to write the requested JSON, targeting 100–110 words per plan, with bounds of 90–120.
We collected the responses under [responses/](responses/). Review packets are constructed from
those stored responses. Each reviewer saw one packet. We collected the review forms under
[reviews/](reviews/). JSON indentation and key order are immaterial.

The response files preserve the versions actually sent for review. The second candidate session
updated six plans about four seconds after we copied its output. To reconstruct the last saved version
of `responses/candidate2.json`, replace the `plan` field of each affected case with the corresponding
text in [late_edits.json](late_edits.json). Only those six strings changed. Both rounds used the
same snapshot. The unit test checks the upper bound on the effect of those changes. For future
evaluations, wait for every session to finish before copying its answers.

The last command needs the repository history at the [recorded revisions](plan_revisions.json).
It reconstructs the follow-up review with panels 3 and 4. We used the first commit that added each
task file. We removed its title, status, date, experiment header and Markdown link destinations,
and collapsed whitespace as for the other plans. This kept design details but left differences in
length and style visible. The four visual-motor task files were first committed alongside their
write-ups. They describe planned procedures, but their commit times cannot independently establish
what was specified before those runs. The scoring command needs only the stored reviews and
the present checkout.

## Repeat with new questions

Use a fresh study directory. Have a preparer read the plans and verify the numbers against the original
reports. Prefer a time cutoff that permits only prior evidence. Have another reader check for hints,
duplicate outcomes and contradictions before collecting responses. Document how cases are sampled.
Lock the prompts, rubric and decision criteria before exposing the tasks to authors.

Give each author a fresh context with only the assigned text. Give reviewers fresh contexts with
only the review packet. Restrict access to the corresponding packet and output file. For stronger
isolation, use separate workspaces without this repository. The pilot used explicit access instructions
and fresh sessions on a shared filesystem. Absolute blinding cannot be guaranteed.

Retain refusals and incomplete responses. Record any intervention, including corrections of formatting
or word count. Preserve raw content. Score the designs separately from forecasts, inspect disagreement
and check proposed improvements against the full historical plans. The cases in this directory are now
public regression examples. They are unsuitable as new blind evidence for a workflow tuned on them.
