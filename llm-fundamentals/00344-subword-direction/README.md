# F344 · Does the model know which way to look?

**Complete · Negative** · [Plan](../tasks/00332-subword-direction.md)
· [Replay](../dev/subword_direction.py) · [Measures](../dev/direction_probe.py)
· [Tests](../dev/test_subword_direction.py) · [Audit](../dev/audit344.py)

**Mixed changed its choice for only 4.45% of the visible passages when
we reversed the requested direction.** It could find the right neighbor
against an alternative from another passage 84.79% of the time. It
managed **50.70%** against the neighbor on the other side. The ability
to recognize a related piece has limited value as evidence for predicting
what happens next.

## Same text, two questions

Split a passage into four consecutive 16-subword pieces A B C D. Give
the frozen prediction head only B. Can it pick A over C on a backward
request, then C over A on a forward request? Ask about C as well, using
D and B. Each of the 1,348 retained passages supplied two such queries.
The teacher encoded every candidate separately. Swap the direction
request by reordering the two head inputs and undoing that permutation
on output. The visible representation and the teacher targets stay fixed.

| Model | Other record | Near vs far | Original | Reverse | Mean | Right twice | Changed choice |
|---|---:|---:|---:|---:|---:|---:|---:|
| Copy | 49.63% | 49.52% | 50.70% | 49.18% | 49.94% | 0.26% | 0.63% |
| Paired | 48.48% | 51.11% | 48.48% | 51.48% | 49.98% | 0.33% | 0.70% |
| Sibling | 75.89% | 71.88% | 55.71% | 54.27% | 54.99% | 11.39% | 12.80% |
| Mixed | 84.79% | 72.00% | 51.82% | 49.59% | 50.70% | 2.93% | 4.45% |

Other record puts an alternative from the next row of each eight-record
group against the true partner. Near vs far gives A or D and asks for
the nearest of two choices on the same side. Original and Reverse
are the two equally near choices above. Both directions are always
asked. A deterministic model that ignores direction scores exactly
50% on average and cannot be right twice. There were no ties.
Copy and Paired kept untrained prediction heads. Only Sibling
and Mixed practiced masked prediction.

Mixed was 0.70 percentage points above 50% [0.35, 1.07] but
4.28 points below Sibling [−5.00, −3.58]. Grouped intervals resample
256 original batches of eight, retaining the two visible spans together.
Left and right scores were 59.50% and 41.91% for Mixed, 64.32% and
45.66% for Sibling. No model passed the 60% and two-sided requirements.
Using the visible teacher vector without a direction gave 52.04% on
Mixed's original requests and 50% averaged over the two. Word choice,
punctuation and common story openings could also reveal ordering.

## Qualification and replay

The first prerequisite stopped before scoring. Rejecting every newline
kept only 82 windows. TinyStories uses single newlines within stories.
[The plan correction](../tasks/00332-subword-direction.md#qualification-correction-before-any-comparison)
uses F257's blank-line delimiter, preserving the minimum of 1,000
windows. The log of the first attempt is archived.

Use source `d930287f` and F257, F314, F327 and F332 on a 3090. Run
`make test preflight`, then `make run verify` with a fresh `OUT`.
All four original predictions, target arrays and eight-way scores
matched before the new comparison. Replay was identical and the CPU
recount passed. Artifacts under `~/data/research/llm-fundamentals/exp_00344/`.
