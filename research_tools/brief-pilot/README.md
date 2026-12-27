# Does a compact toolbox help agents combine methods?

**27 December 2026 · Usability check.** The full brief gave the best answers in this small trial.
Use `./research brief` for research sessions, with `--short` when space is tight.

| Starting material | Characters | Reviewer 1 /24 | Reviewer 2 /24 | Mean /24 |
|---|---:|---:|---:|---:|
| Existing category index | 748 | 23 | 21 | 22 |
| Short guide with one lesson per category | 3,433 | 21 | 21 | 21 |
| Same guide with every method title | 8,535 | 24 | 24 | 24 |

The full brief used about 6% of the characters of the 141,736-character toolbox at the time
of the test. These counts cover starting text only. All three sessions used 16 additional
lookups. The total amount of text retrieved varied. The guide draws attention to possible
tools. Consult the reports before relying on them.

## How the agents used it

One preparer wrote four new questions and a key before seeing the brief. The questions
covered recovering motion from sensors, applying a delayed cue to controls, diagnosing
a changed symbolic interface and allocating memory between text counts and practice.
Each fresh session received one starting guide, the same four questions in order and the
same lookup interface. It could search five hits at a time, open a named tool or read
the first 3,500 characters of an original report. Answers had a 110-word limit each.

On the memory question the full guide helped the agent locate **Choosing which endings
to store** and **Choosing experiences for replay by surprise**. It proposed ranking
suffixes by forecast gain per byte and comparing high-error passages against equally old
random passages. This connects [F59](../../llm-fundamentals/00059-packed-branches/README.md)
to [V25](../../visual-motor-agent/00025-long-life-memory/README.md). The combination is untested. Building the ranking
needed full counts, so peak construction memory remains an issue.

The short guide's agent instead suggested smoothing and cited generated retention tests.
Those reports did not test which passages to save for practice. The index agent found the
two relevant tools but missed some details elsewhere. All agents gave defensible controls.

## Limits and audit

Two fresh reviewers saw the same answer sets with rotated anonymous labels. They gave
one point each for two methods, a concrete supported finding for each method, a matched
control and handling a practical limitation. Equivalent methods were allowed. The rubric
was set after collecting answers and before review. The short guide and full guide differed
only in the method titles. One session per guide, one model family, four cases and a ceiling
score make this weak evidence about future performance. The review judged written designs.
None of these proposed combinations was trained or tested here.

[Questions, key, answers, lookups and raw grades](pilot.json) preserve the text with a generic
name for the temporary lookup script. The label map in each review decodes A, B and C.
For a score, sum the six binary grades for the same guide across the four questions.
Use fresh questions before tuning the guide. The aggregate can be checked with
`python3 -m unittest research_tools.test_catalog`.
