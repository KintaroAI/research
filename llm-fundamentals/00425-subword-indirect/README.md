# F425 · Refresh restored access but weak retrieval still hurt prediction

**Search passed. Prediction failed.**
[Plan](../tasks/00413-subword-indirect.md) · [Checks](../tasks/00413-subword-indirect.json)
· [Query and reader](../dev/subword_indirect.py) · [Search and scoring](../dev/indirect_probe.py)
· [Tests](../dev/test_subword_indirect.py) · [CPU audit](../dev/audit425.py)
· Source `c3c6dadd` · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00425/001_indirect/verified.json)

**A later passage found 124 of 531 original targets among eight
candidates after refresh, up from zero. A simple word-overlap
index found 320.** On the next 32 subwords, using the refreshed
index unconditionally cost 0.11590 extra bits per subword against
recent context alone. Word overlap saved 0.08964. Preserving
access to a weak index left a separate problem of how much to
trust the passages it supplied.

## What the question contains

Keep [F417](../00417-subword-vintages/README.md)'s immutable roots
and both banks of 1,024 records. Each 64-ID record was written by
either F354 Split or F396 Practice, evenly mixed. Use the reader
from [F411 Pair](../00411-subword-pairpractice/README.md) after
two continuations of 12,288 updates. Swap writing dates and repeat
so every eligible target is tested on both dates. The same 531
questions underlie both tests. Each search sees the other date's
records too. The wanted address and date remain hidden from search.

Take 32 observed subwords immediately after the stored passage
and predict 32 more. Require the full 128-ID sequence to stay
within a story. Discard any question sharing four consecutive IDs
with its preceding passage. This leaves 262 questions in bank one
and 269 in bank two. Keep all candidate rows. No 16-ID query fragment
occurs anywhere in its bank's source records. Repeated words, shorter
phrases and neighboring sentence structure remain. These questions
ask for adjacent evidence. They are neither paraphrases nor a test
of long interruptions.

## How to use the records

For each observed passage, take the FP64 mean of two independent
16-subword Pair key projections stored at FP16. Record keys average
four such projections. Rank all 1,024 entries by FP64 cosine,
except for Lexical. Lower slot breaks ties. Read the same Pair
decodes of the stored roots in every arm.

* **Saved** keeps each key from its writing date.
* **Refresh** recomputes the current key from what Pair can decode
  from that old root. No original text enters the rebuild.
* **Fresh** builds the current key directly from original text.
  Only the index gets this privileged reference.
* **Lexical** sums inverse document frequencies of distinct subword
  IDs shared by the decoded passage and question. Count IDs containing
  an ASCII letter. Use ln(1,025 / (1 + count)) from that mixed bank.

For each of the first eight candidates, prepend the decoded 64
subwords and use the frozen [F258](../00258-subword-dense/README.md)
Transformer to predict the observed 32 subwords. Select the lowest
total cost, breaking ties by retrieval rank. Fix every choice
before scoring any future target with that record. Reveal earlier
true targets after predicting them. Recent uses only the question.
Located supplies the correct record by address. Wrong shifts the
address by one within its bank.

## Did the correct record get through?

Counts are per 531 questions. Joint requires the chosen record to
be the true one and its decoded 64 IDs to be exact. Intermediate
choices include incorrect selections. No same-position quote from
the old record enters the observed query.

| Search | Target date | First by index | Among eight | Chosen by reader | Joint | Intermediate choices |
|---|---|---:|---:|---:|---:|---:|
| Saved | Original | 0 | 0 | 0 | 0 | 531 |
| Saved | Intermediate | 43 | 159 | 159 | 149 | 531 |
| Refresh | Original | 34 | 124 | 124 | 121 | 211 |
| Refresh | Intermediate | 34 | 125 | 125 | 119 | 321 |
| Fresh | Original | 34 | 125 | 125 | 121 | 211 |
| Fresh | Intermediate | 34 | 125 | 125 | 119 | 321 |
| Lexical | Original | 153 | 320 | 320 | 303 | 96 |
| Lexical | Intermediate | 153 | 320 | 320 | 300 | 436 |

The reader selected the right source every time the list contained
it. This is a favorable case for predicting which passage came
immediately before 32 known tokens. It says little about choosing
when words are missing between the two. The reader was forced to
use whichever candidate won, including when none was right.

Use 5,000 paired percentile bootstrap draws of eligible windows
within each bank. Keep both assignments and all target IDs together.
Seed 4251. Differences below are percentage points with 95% intervals.

| Top-eight change | Original | Intermediate |
|---|---:|---:|
| Refresh minus Saved | +23.35 [19.77, 27.12] | −6.40 [−9.04, −3.77] |
| Refresh minus Fresh | −0.19 [−0.56, 0.00] | 0.00 [−0.94, 0.94] |
| Refresh minus Lexical | −36.91 [−42.18, −31.64] | −36.72 [−42.00, −31.45] |

Refresh passed the positive original-date gain and kept both dates
within two points of Fresh with their lower bounds. Intermediate
retrieval fell relative to Saved, which had favored intermediate
records. The current full-text key reference itself finds the answer
in fewer than a quarter of cases. As in
[F365](../00365-subword-prekeys/README.md), neighboring key training
does not guarantee that pooling keys will find a related passage.

## What happened to the next words?

Average both dates equally. **Absent** restricts to 8,495 of
16,992 future positions whose target ID occurs nowhere in the
original 64-subword source. Lower costs are better. Savings are
relative to Recent, with the same paired intervals.

| Earlier context | Bits per subword | Absent | Savings [95%] |
|---|---:|---:|---:|
| Recent only | 2.54690 | 3.20732 | 0 |
| Located | 2.25906 | 3.09854 | +0.28785 [0.26652, 0.30955] |
| Wrong | 2.96375 | 3.54520 | −0.41685 [−0.44494, −0.39044] |
| Saved | 2.69869 | 3.32552 | −0.15179 [−0.17053, −0.13263] |
| Refresh | 2.66280 | 3.30906 | −0.11590 [−0.14195, −0.08964] |
| Fresh | 2.66349 | 3.31237 | −0.11659 [−0.14301, −0.09027] |
| Lexical | 2.45726 | 3.20373 | +0.08964 [0.06022, 0.11990] |

Refresh saved 0.03588 bits [0.01696, 0.05553] over Saved but
missed both prediction criteria. It lost 0.20554 [0.16849, 0.24283]
to Lexical. The latter's advantage over Recent on absent IDs was
only 0.00359 bits. The supplied true record improved those same
positions by 0.10878. These are descriptive subsets.

## Is the learned index redundant?

A descriptive recount of the two selected-address arrays shows
some complementary cases. On original targets Refresh alone got
41 right, Lexical alone 237, both 83 and neither 170. On
intermediate targets those counts were 43, 238, 82 and 168.
An equal-cost combination has yet to be tested. The gap between
the two best candidates' costs on the observed 32 IDs was much
larger for correct than incorrect selections. Its median was
54.72 versus 6.10 bits for Refresh and 59.09 versus 6.99 for
Lexical, pooling both assignments. This is a post hoc observation
on a reused panel. Test a refusal rule on new material before
using it to choose when to trust an older record.

Use the following check on `records.npz`, with NumPy as
`np` and the loaded arrays as `a`.

```python
rows = a['loc']
hit = {k: a[k+'Choice'] == rows for k in ('Refresh', 'Lexical')}
for k, ok in hit.items():
    p = a[k+'Price'].astype('f8')
    cost = (p[..., 0]-p[..., 1]).sum(-1) / np.log(2.)
    gap = np.diff(np.sort(cost, axis=2)[:, :, :2], axis=2)[:, :, 0]
    print(k, np.median(gap[ok]), np.median(gap[~ok]))
for age in (0, 1):
    i = ((rows % 2 != age).astype(int), np.arange(len(rows)))
    r, l = hit['Refresh'][i], hit['Lexical'][i]
    print((r & ~l).sum(), (l & ~r).sum(), (r & l).sum(), (~r & ~l).sum())
```

## Cost, checks and limits

Refresh requires decoding and re-encoding every stored root.
Lexical builds its counts from decoded text. Each trial checks
1,024 records, then prices eight candidates on 95 input positions
each and runs 127 positions with the winner for future scoring.
That is 887 reader positions versus 63 for Recent, excluding
query encoding, index construction, payload decoding and padding.
The main comparison took 6.18 seconds under shared load on a
4090 using archived F417 projections and Pair reads. It does
not measure the time to refresh a live index.

The seven setup groups passed. Fresh reached 125 top-eight hits
(64 and 61 by bank) against four after shifting addresses and
a random expectation of about four. It cleared three times
chance overall and twice chance in each bank. Located saved
at least 0.28769 bits over Recent and 0.70445 over Wrong at
either date. The thresholds were 0.01 and 0.02. Pair query
projections on the 4090 had minimum cosine 0.99980 and mean
0.99996 against 2,048 corresponding archived 3090 projections,
above 0.995 and 0.9999. Cross-device results can differ.

Four tests passed. Altering neighboring text left the retained
component fixed. Changing the current and all later targets
left the current prediction fixed. Fresh-process replay matched
the saved arrays. A separate CPU self-review checked eligibility,
4,248 shortlists and their observed costs, future loss arithmetic,
27 paired intervals and both decisions. The reader and writer stayed
frozen. No closed data or fitting.

Use F257, F258, F411 and F417 with the [Makefile](Makefile).

```sh
export OUT=$(mktemp -d)
make test preflight
# Inspect setup.json and record admission before scoring.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
