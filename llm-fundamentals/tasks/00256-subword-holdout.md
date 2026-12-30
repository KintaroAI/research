# F268 · Hold out natural animal neighborhoods before testing the models

Build a panel for finding one animal from another expression in
independent stories. [F267](../00267-subword-animals/README.md)
controls the grammar. Here each gallery member is a real fragment
from a different story with different surrounding words. Labels are
word families and a proxy for related concepts. No model scoring
or learning in this study.

## Inputs and filtering

Reuse [F235](../00235-deep-names/README.md) and
[F242](../00242-path-transfer/README.md) open source manifests.
Exclude all canonical documents from data00 through data24 and
data49, including unused tails, plus all report and pilot documents
in F235 and F242. Check against the actual F146 training manifest
and open data30–32 only for new examples. Earlier open studies
scanned these files. Do not touch the closed exam.

Take exactly eight ordinary IDs from an intact story tokenized by
[F257](../00257-subword-corpus/README.md), each a complete ASCII
word preceded by one space. Reject broken edges, punctuation,
quotes, sentence boundaries, extra panel animals including plurals,
ambiguous uses such as bunny as a name, and obvious toy, costume,
picture or imagined stand-ins. The lowercase target must be a
single ID, the fourth or seventh word. Use four classes in order.

| Side A | Side B |
|---|---|
| cat | kitten |
| dog | puppy |
| rabbit | bunny |
| horse | pony |

Every episode has all eight words once. The four words on one
side have the same position. The other side uses the other
position. Choose 32 episodes per orientation. Require independent
documents within and across episodes. Reject training copies of
the eight actual IDs. Exclude duplicate masked windows and
repeated six-word contiguous runs after masking the target.
Screen content overlap across sides of each episode with a
predeclared stop list and simple suffix and irregular normalization.
Count residual overlap including function words. Apply fixed
filters and seeded ordering before scoring any model.

## Decision

Require all 64 episodes (512 report windows) and at least two
additional pilot episodes, one per orientation. Check a blinded
preview before model scoring. Review all chosen windows for
apparent names, figurative uses or images of the animal. Log any
exclusions before an outcome, never use a model to select cases.
Freeze common-word and ambiguity rules in code. If a balanced
panel cannot be built, report coverage and stop. Confirm independent
re-creation from the sources, exact byte and ID boundaries,
held-out labels and no leakage across the two sides. Include a
known duplicate, masked near-copy, shared stem and invalid role
as negative controls. Stop on a missing input, failed control,
recount disagreement or any command over 30 minutes. Run on CPU.
