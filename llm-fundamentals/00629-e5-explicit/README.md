# F629 · A generated name can connect a past event to new facts

[Explore the questions](/home/user/data/research/llm-fundamentals/exp_00629/001_explicit/index.html) · [Results](/home/user/data/research/llm-fundamentals/exp_00629/001_explicit/) · [Plan](../tasks/00617-e5-explicit.md) · [Campaign](../../MEMORY_SIX_HOURS.md)

**The stored event gave 3,938 correct two-answer chains out of
4,096. Original text gave 3,942.** All 32 decisions were correct
in 100 of 128 panels using the event vector and 99 using text.
This passes the planned criteria. The difference of one panel is
inconclusive. Repeating the actual generated name in the next
question was important. A program supplied this binding operation,
both question templates and the original event address.

## A small intervention

[F627](../00627-e5-reader/README.md) froze a transfer in one E5
vector before introducing any visit. The adapter learned to
reconstruct five changing positions in an eight-token input. Here
Qwen2.5-3B-Instruct receives that continuous event. Ask who had the
box before or after the transfer. Wait for the unrestricted next
token, then append it to the same context with the turn boundary.
Only then introduce two city statements.

For example, if the model produces John, append two visits and ask
“Which city did John visit?” In [F628](../00628-e5-bridge/README.md)
we asked about “that person” after the same visits. Here
[the program](../dev/e5_memory/explicit.py) repeats the actual model
token. It uses the spaced token ID in the question. A mistaken name
propagates. An empty transfer generated “user”, so the program asks
about user. There is no name extracted from the visits or a gold
answer supplied to the model. The reader uses two full prefills.
No weights changed in F629.

## Qualify the change with original text

| Pilot format | City / 512 | All 32 / 16 | Correct for both actor orders / 256 |
|---|---:|---:|---:|
| F627 direct answer with all facts | 382 | 0 | 126 |
| F628 generated name, then pronoun | 298 | 0 | 53 |
| F629 generated name, then repeat it | **487** | **11** | **231** |
| F629 no original transfer | 250 | 0 | 0 |
| F629 substitute the reversed name | 25 | 0 | 0 |

F629 kept all 298 correct F628 responses and gained 189. Reversing
the display order of the visits kept the same answer on 231/256
pairs, up from 93. The program repeated a name that had already
been generated correctly before every pilot visit. F628 is the
controlled comparison on the same pilot. F627 also changed the
timing of the questions. The pilot motivated the change. Neither
previous format used any main city requests.

## Main comparison

Cross actor order, verb, time of ownership, assignment of cities
and display order, giving 32 variants per panel. Keep both people
and visits fixed while changing the transfer. Only test the
continuous event after the original, exchanged and empty controls
pass again. There are 4,096 rows from 128 panels and 24 previously
unseen name pairs in the adapter split. Each first answer is reused
for all four visit variants. There are 384 distinct transfers and
4,064 distinct transfer and second-question inputs including the
requested time and visits.

| Source | Correct owner | Raw city | City | Both | City panels | Both panels |
|---|---:|---:|---:|---:|---:|---:|
| Original text | 4,060 | 3,943 | 3,943 | 3,942 | 99 | 99 |
| Continuous event | 4,056 | 3,939 | 3,939 | **3,938** | **100** | **100** |
| Empty event | 0 | 1,986 | 1,986 | 0 | 0 | 0 |
| Text with exchanged name | 28 | 156 | 148 | 27 | 0 | 0 |
| Continuous with exchanged name | 40 | 155 | 155 | 39 | 0 | 0 |
| Opposite event and its name | 40 | 156 | 156 | 39 | 0 | 0 |

Raw city counts only the second answer. City also requires an
untied first prediction. Both requires two correct answers. Exact
ties at either step fail. A generated name from the opposite event
can occasionally be correct if the first answer to that other event
was itself wrong. Exchanging the name changes its two occurrences
while preserving the old event. Opposite event uses the actual
reversed transfer and its output, by verified permutation.

| City breakdown | Before / after | Gave / received | Both orders correct / 2,048 | Unchanged across display swaps / 2,048 |
|---|---:|---:|---:|---:|
| Original | 1,988 / 1,955 | 1,995 / 1,948 | 1,895 | 1,929 |
| Continuous | 1,989 / 1,950 | 1,994 / 1,945 | 1,891 | 1,929 |
| Empty | 982 / 1,004 | 993 / 993 | 0 | 376 |

**Decision.** The continuous path completed 96.14% of chains,
above 70%, and retained 98 of 99 original city panels. It gained
two and lost one against text. The paired 95% interval on complete
panels was −1.65 to +3.57 percentage points. Against each of
empty, exchanged and opposite memory it gained 100 and lost zero,
interval +65.33 to +88.43 points. Resample whole name pairs 20,000
times with seed 628. These intervals do not cover new templates,
model choices or a different training run.

## Where did the remaining errors come from?

Of the 158 broken continuous chains, 40 began with an incorrect
owner. Another 118 failed the city lookup despite a correct name.
Text also failed 118 times after a correct first answer. Only ten
final predictions differed between text and continuous memory.
Even an intact memory and an explicit reference do not guarantee
a correct final answer. The biggest remaining source of error in
this particular setup is downstream use of the retrieved detail.

## Cost, limits and reproduction

One 3090. The 1,024 original first prompts used 32 positions each.
The 4,096 second prompts used 64 each. That is 294,912 processed
positions per intact arm when reusing the first answer across four
counterfactual variants. An individual request costs 32 + 64 input
positions without cache sharing. The continuous arm took 4.12 s
then 28.98 s in the two phases, and text took 4.32 s then 28.61 s.
Peak device allocation was 6.69 GB. This excludes the cost of
training the interface and encoding the memory, documented in F627.

The result establishes a usable, program-supplied binding in a
controlled grammar. It does not establish that the reader can invent
the sequence of questions, retrieve the event independently, or
reason with opaque summary tokens. Test a shorter prefix trained
against internal states before claiming that last capability.

[Question construction](../dev/e5_memory/explicit.py) · [Run](../dev/e5_memory/explicit_run.py) · [Context](../dev/e5_memory/bridge_path.py) · [Scoring](../dev/e5_memory/bridge_score.py) · [Audit](../dev/e5_memory/explicit_audit.py)

The 11 preflight checks included F628 source identity, actor swaps,
grammar, generating the question under altered answer labels and
equality between token-ID and embedded input logits. The CPU audit
independently rebuilt assignments, emitted-token provenance, panel
counts, display diagnostics and paired bounds. A fresh GPU replay
checked both unrestricted top scores and IDs and every generated
question. Run at `941836aa`, audit `312b2fa7`, integrated tag
`exp/00629`. Verified 1 January 2027. No closed evaluation.

With F627, F628 and the pinned Qwen weights present, from the root

```sh
make -C llm-fundamentals/00629-e5-explicit all OUT="$(mktemp -d)"
```
