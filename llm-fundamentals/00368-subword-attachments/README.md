# F368 · Swapping sentence order breaks the actor match

**Negative on ordinary search. Separate keys per actor helped.**

[Try the comparisons](/home/user/data/research/llm-fundamentals/exp_00368/001_attachments/examples.html)
· [Plan and examples](../tasks/00356-subword-attachments.md) · [Requirements](../tasks/00356-subword-attachments.json)
· [Inputs](../dev/attachment_panel.py) · [Experiment](../dev/subword_attachments.py)
· [Scoring](../dev/attachment_probe.py) · [Tests](../dev/test_subword_attachments.py)
· [CPU audit](../dev/audit368.py) · [Browser](../dev/attachment_examples.py)
· [Results](/home/user/data/research/llm-fundamentals/exp_00368/001_attachments/verified.json)

The ordinary Paired search key chose correctly on **245 of 256**
comparisons when the two noun meanings appeared in the same order.
Reversing their order dropped it to **7 of 256**. Its answers
agreed with simply following the first name on 494 of 512 decisions.

Every stored message recovered both sentences and their actors
exactly. Reading one sentence at a time and explicitly matching
the same actor across passages gave **416 of 512** (81.25%).
That method supplies actor selection and sentence boundaries and
uses two keys. It is a diagnostic of what those extra steps can
recover. The original search failed.

## Try reversing both options

[Case 9](/home/user/data/research/llm-fundamentals/exp_00368/001_attachments/examples.html#case=9&method=Paired-Key)
asks about Tim tying a bow around a gift and Sam aiming his bow
at a deer. One option links Tim to a bow in his hair and Sam to
shooting an arrow. The other swaps just the two names. The first
keeps both actors linked to the same uses.

Paired chose correctly when the hair came before the arrow. In
[case 11](/home/user/data/research/llm-fundamentals/exp_00368/001_attachments/examples.html#case=11&method=Paired-Key),
the same reference faces the same two options with both sentence
orders reversed. The incorrect assignment now scored −.271 against
−.310 for the correct one. Switch to
[LocalKey](/home/user/data/research/llm-fundamentals/exp_00368/001_attachments/examples.html#case=11&method=LocalKey).
The correct assignment scores .243 and the incorrect one −.430
in either order.

## Exact recovery and search give different answers

[F363](../00363-subword-homographs/README.md) found that surrounding
text often predicts which meaning of a noun is present. Here **both
meanings are always present**. Use the same eight nouns. In each
16-ID passage, each of two people takes one action. The alternatives
have the same two sentences and identical token counts. They differ
only at the subject IDs. The query uses different descriptions with
no shared content stems after removing names and the noun under
the F268 filter. Function words can overlap.

Use the frozen [F332](../00332-subword-align/README.md) models.
Copy learned reconstruction. Paired also matched neighboring passages.
Unpaired displaced the intended neighbors by one block. Compare the
512-coordinate stored message and the 128-coordinate FP16 key.
Center each view across 16 passages of one spelling and name pair,
then compare by cosine. Centering uses evaluation examples without
their labels. Each question is an independent choice between two
options. A tie earns half credit. Chance is 50%.

| Reading | Overall | Aligned | Reversed | A to B | B to A | Words above chance |
|---|---:|---:|---:|---:|---:|---:|
| Token counts | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% | 0 |
| First name | 50.0% | 100% | 0% | 50.0% | 50.0% | 0 |
| Stored message, each model | 50.0% | 100% | 0% | 50.0% | 50.0% | 0 |
| Copy key | 51.2% | 95.7% | 6.6% | 50.8% | 51.6% | 5 |
| Unpaired key | 50.4% | 86.7% | 14.1% | 50.8% | 50.0% | 3 |
| **Paired key** | **49.2%** | **95.7%** | **2.7%** | **49.2%** | **49.2%** | **1** |
| Sorted | 62.5% | 62.5% | 62.5% | 64.1% | 60.9% | 5 |
| LocalCounts | 59.4% | 59.4% | 59.4% | 59.4% | 59.4% | 4 |
| LocalTable | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% | 2 |
| LocalKey | 81.25% | 81.25% | 81.25% | 81.25% | 81.25% | 6 |

Replacing both names with Max made all comparisons tie. For every
model, subtracting that masked reading from the original message
or key reproduced the first-name shortcut exactly.

Paired missed the 62.5% target, 60% in both topic orders, 55%
in both search directions, six words above chance and a five-point
margin over controls. Its one-sided probability was .922 over
all 256 ways to reverse the labels on one side per noun. This
keeps all orders, paraphrases and names for a word together.

## What recovering the sentences buys

All 768 original readings across three models restored the text
exactly. So did the 768 readings with names replaced. Re-encoding
unchanged decoded text restored the original Paired key bit for bit,
using the check suggested by [F364](../00364-subword-reencode/README.md).
The decoder preserves enough information to read off the actor and
the sentence. This does not establish an abstract actor representation.

* **Sorted** decodes and puts both sentences in alphabetical order
  by first name before re-encoding them together. It scored 320 of
  512 with a word-swap probability of .109.
* **LocalCounts** puts token counts for each decoded sentence in
  the corresponding actor slot. **LocalTable** uses the mean of
  the Paired model's input embeddings for that sentence.
* **LocalKey** repeats each recovered eight-ID sentence twice to fill
  a 16-ID input. It encodes each actor separately with the same
  frozen Paired writer and concatenates both keys in alphabetical
  order. It scored 208 of 256 in each order. Its word-swap
  probability was .039, a descriptive comparison among multiple
  diagnostics.

| Correct out of 64 | bow | wave | match | trunk | club | line | crane | spring |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Paired key | 31 | 31 | 34 | 32 | 31 | 30 | 31 | 32 |
| Sorted | 48 | 40 | 40 | 32 | 32 | 16 | 48 | 64 |
| LocalKey | 64 | 28 | 64 | 4 | 64 | 64 | 64 | 64 |

The separate keys missed 60 of 64 trunk decisions and did worse
than chance on wave. Both name pairs were otherwise promising
in aggregate (79.7% and 82.8%). All local readings have identical
scores under sentence reversal by construction. The comparison
covers two short, fully aligned sentences and exactly two subjects.
A learned system would still need to discover the relevant parts
and align them without supplied slots.

Each stored message uses 1,024 bytes. A single cached key adds
256 bytes. Two local keys add 512 bytes and double the number of
coordinates compared. Here the local path also needs decoding and
two extra encodings of the repeated sentences. These counts exclude
model weights, intermediate buffers and high-precision centering.
No latency comparison was attempted.

## Verification

Two agents checked the readability and intended meanings of all
64 authored descriptions before scoring. No independent human
annotation. Two sets of descriptions and two pairs of names yield
256 unique passages. Presenting alternatives in both orders gives
512 decisions from eight word families. The templates and vocabulary
are deliberately narrow. None of the original or name-masked passages
occurred in the F257 stream or the F314 Eight and F327/F332 altered
training blocks. All input IDs had training exposure.

Source `d11100e4`. Use the [Makefile](Makefile), the 3090 and the
F363 archive and dependencies. All F363 controls and new input-order
checks reproduced. Eight unit tests passed. Replay matched all arrays
and the score file exactly. The CPU audit checked all 24 readings,
training exclusions, subject assignments, projections and verdicts.
Offline Chromium checked all 512 choices, order and name switches,
case links and mobile and desktop layouts. No training or closed
exam. The data and logs are under
`~/data/research/llm-fundamentals/exp_00368/`.

```sh
export OUT=$(mktemp -d)
make test preflight
# Check setup.json and admit before scoring.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
