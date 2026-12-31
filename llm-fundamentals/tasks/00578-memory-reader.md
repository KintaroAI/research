# F590 · Can a frozen reader follow two independent changes?

Decide whether Qwen/Qwen2.5-3B-Instruct at
aa8e72537993ba99e69dfaafa59ed015b17504d1 is a capable reader
for a compressed-memory test. Use local Transformers 5.2.0, BF16,
SDPA on the 4090. No fitting, retrieval, or closed exam. Keep one
context. Supply the two correct English records, followed by a
question. A assigns two objects to two colored boxes, B assigns the
boxes to two people. Ask who has an object. Each scene supplies
both questions crossed with independently swapping each assignment.
The same record must appear under both questions and both versions
of the other record. Vary clause order independently between A and B.
Report direct wording and inverse wording for the same scenes.
Hold out object and person pairs for testing later adapters. Use
a fixed open generator with 32 setup scenes, 128 different main
scenes (seed 590), and no choice of reporting examples by performance.

## Setup and stopping rule

First check the two published safetensor digests, tokenization and
alignment of the embedded inputs against input IDs. Verify exact
paired targets with fixtures (oracle, each missing record, an always
wrong answer, ties). A fixed choice or a predictor seeing just A or
just B can win at most half of rows and zero complete groups of eight.
Test explicit answers through the actual prompt and readout on the 32
pilot scenes per wording, requiring at least 95% correct. This lenient
copy floor allows rare misses while ruling out a broken readout.
Check that replacing one record by a constant while holding all
other inputs fixed kills every complete group. Recheck after a prompt,
reader or scorer change. On pilots only allow choosing between a
minimal name-only question and a version with an explicit instruction
to connect the records, maximizing the weaker complete-group score,
breaking ties by total rows then minimal prompt. If neither works report
the text limit before considering adapters.

## Comparison

Use the last hidden state to score the two candidate names under
the original LM output matrix. Choices are scorer-only. Ties miss.
Also report unconstrained first-token success. Correctness must track
both swaps for *both* questions in a scene. Measure all eight rows
correct per scene and all four within question, Wilson 95% for the
primary scene rate and paired bootstrap over scenes for differences.
Full text is primary, individually erase A or B and supply only a
compact symbolic rendering of the same two lists as controls. Relative
to F293's 374/512 simpler paired text wins, require at least 50%
perfect scenes and 85% rows on each wording used for subsequent
reasoning claims. A point miss rejects that wording. Crossing a
scene-rate threshold only within the interval is inconclusive.
Measure time, actual positions, memory, full predictions and verify
by re-running on identical inputs and independently recounting.
No claim about free-form reasoning, scaling, or general semantics.
