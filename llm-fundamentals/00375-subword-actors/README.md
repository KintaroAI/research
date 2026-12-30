# F375 · Actor alignment when the two roles survive compression

**All 5,120 actor matches were correct across the two main panels.**
Learned addresses reproduced the choices made with supplied roles.
They selected the correct passage 416/512 times on Original and
1,700/2,048 on Fresh. The [registered decision](../tasks/00363-subword-actors.md)
is **negative**. Gains over the stronger training control were 7.81
and 7.23 percentage points. Both missed the required ten. All other
gates passed, including accuracy for each topic order.

## What learned

[F368](../00368-subword-attachments/README.md) tested passages
containing both meanings of a noun. Two candidate passages contain
the same words. Swapping the actors changes which one is correct.
Its ordinary whole-passage key succeeded 245/256 times in one order
and 7/256 times in the other. Supplying a local key per actor gave
81.25%. Could a learned address recover that local comparison without
extracting the name?

Each frozen Paired message represents eight subword IDs. A shared
network maps its 512 coordinates to 32 normalized numbers. Training
paired independent random strings whose only guaranteed match was
their first ID. No English sentence, actor label or test ID entered
this fit. The generator specifies the first position. The frozen
writer already knew the vocabulary.

* **Matched** learned which rows belonged together. **Displaced**
  used the same steps, initialization and data with each matching
  column shifted by one. **Initial** kept the common start.
* **Raw** used the whole child message to match. **First** matched
  the first ID from decoded text. **Supplied** used known roles.
  These last two are deterministic diagnostics.
* Match both query children to those in each alternative independently.
  The learned and Raw paths maximize summed address cosine and receive
  no text, word locations, name slots or meaning labels. A separate
  frozen key supplies the content score. Merge two copies of each
  child message, read the 128-value key and compare the concatenated
  pair in the inferred alignment. Only that content cosine ranks the
  alternatives. We used no centering. Every method gave identical
  choices after shuffling each passage's two children.

## Match versus choice

A match pairs **both** actors with one candidate. A choice compares
the two candidates. There are twice as many matches as choices. Rates
are percentages. Both topic orders had equal rates for every method,
as expected for an order-invariant comparison.

| Address | Original match | Choice | Fresh match | Choice | Shift match | Choice |
|---|---:|---:|---:|---:|---:|---:|
| Matched | 100 | 81.25 | 100 | 83.01 | 99.22 | 75.59 |
| Initial | 70.31 | 72.66 | 80.08 | 75.39 | 79.49 | 73.05 |
| Displaced | 72.66 | 73.44 | 77.15 | 75.78 | 74.41 | 64.06 |
| Raw | 74.22 | 75.00 | 90.63 | 79.49 | 87.30 | 73.83 |
| First | 100 | 81.25 | 100 | 83.01 | 50.00 | 50.78 |
| Supplied | 100 | 81.25 | 100 | 83.01 | 100 | 76.76 |

Even perfect matching under this content score fell short of the
required margin over Displaced. Correcting the alignment helped
264 Fresh choices and hurt 116 compared with Displaced. Relative
to Raw, Matched gained 3.52 points on Fresh. With direct access
to the decoded first ID, the deterministic rule already reproduced
every primary choice.

**Shift** moved each final period to the front. First tied on every
match. Matched aligned 4,064/4,096 pairs and chose correctly
1,548/2,048 times. This test moves the name just one position in
every child, yielding boundary fragments. Matching a nearby repeated
symbol could suffice. Transfer to variable positions, grammatical
subjects or several competing shared names remains open.

## Where it broke

| Matched choices | bow | wave | match | trunk | club | line | crane | spring |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original, each /64 | 64 | 20 | 64 | 12 | 64 | 64 | 64 | 64 |
| Fresh, each /256 | 256 | 140 | 256 | 60 | 240 | 252 | 240 | 256 |
| Shift, each /256 | 204 | 136 | 256 | 44 | 152 | 244 | 256 | 256 |

On Original, **wave** and **trunk** account for every missed decision.
Supplied alignment produces the same errors. F368 centered by word
and name pair, giving 28 and 4 hits on these words. The equal total
of 416 is an aggregate coincidence.

## Damage check

[F372](../00372-subword-binding/README.md) stopped before fitting.
The new prerequisite required intact actors and target nouns at the
intended slots and at least 99% exact children per panel. The same
two readbacks remained damaged. “Bill fed a crane by the lake.”
became “Bill Bill a crane fun the lake.” in both orders. Original
and Shift decoded completely (512 and 2,048 children), Fresh in
2,046/2,048. The lookup used the saved message directly. Only First
takes its address from decoded text.

The entire affected Fresh block covers the second crane set with
Bill and Joe, 16 decisions. Twelve directly involved an affected
query or candidate. All methods chose correctly throughout the block.
The clean remainder yielded the same overall conclusion.

| Address | Block matches /32 | Direct matches /24 | Remaining matches /4,064 | Remaining choices /2,032 |
|---|---:|---:|---:|---:|
| Matched | 32 | 24 | 4,064 | 1,684 |
| Initial | 16 | 12 | 3,264 | 1,528 |
| Displaced | 24 | 16 | 3,136 | 1,536 |
| Raw | 32 | 24 | 3,680 | 1,612 |
| First | 32 | 24 | 4,064 | 1,684 |
| Supplied | 32 | 24 | 4,064 | 1,684 |

## Scope and verification

One start. The [F372 fit](../tasks/00360-subword-binding.md) kept
all 194 evaluation IDs and another 256 pilot symbols out of training.
The 69,792-parameter readout used 30,720 synthetic pairs and four
passes, 1,024 CPU updates per learned arm. Mean contrastive loss per
pass was 0.362, 0.063, 0.040 and 0.032 for Matched and 4.891, 4.772,
4.748 and 4.709 for Displaced. On independent 64-way matches with
unseen first IDs, Matched found 2,047/2,048, Raw 389, Initial 138
and Displaced 104. No pilot tuning.

Two cached FP32 addresses and two FP16 content keys use 768 bytes
per passage in addition to any stored payload. Matching two actors
compares four address pairs, then the aligned content. No speed
or scaling claim. The assessment uses eight words, 64 authored
descriptions, two original and eight fresh name pairs, known
boundaries and one fixed model. It tests transfer to different IDs
within this format. The comparisons share text and are dependent.
No closed data.

Source `d230f4d5` plus F372 `f4905950`. The [Makefile](Makefile)
uses the F372 and F368 archives and their dependencies. Ten tests
passed. Preflight reproduced all F372 reads and the F368 centered
reference. Retraining reproduced every saved array and the score JSON
exactly. An independent CPU audit checked input exclusions, readbacks,
projections, fitted addresses, pilot, assignment scores, block
membership, all six methods and the decision. Peak GPU memory reserved
was 773,849,088 bytes. Logs and arrays are under
`~/data/research/llm-fundamentals/exp_00375/`.

```sh
export OUT=$(mktemp -d)
make test preflight
# Check the new evidence and record admission before fitting.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
