# F422 · Refreshing eight candidates misses too many older records

**Negative.** [Plan](../tasks/00410-subword-openquota.md)
· [Checks](../tasks/00410-subword-openquota.json)
· [Replay](../dev/subword_openquota.py) · [Shortlists](../dev/openquota_probe.py)
· [Tests](../dev/test_subword_openquota.py) · [CPU audit](../dev/audit422.py)
· Source `0e085ae0` · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00422/001_openquota/verified.json)

**The shortlist alone made the eight-record goal unattainable.**
With four slots per writing date, 2,630 of 8,192 original targets
made the list. Recovering 80% of full refresh required at least
2,951. Current keys selected 1,989. Reopening 128 candidates reached
3,504, but after eight queries the same number of record updates
could have rebuilt the entire bank.

## What can be reopened?

Use [F417](../00417-subword-vintages/README.md)'s Pair reader
after two continuations of 12,288 updates each. The two dates
refer to the original writer and the writer after the first
continuation. Each bank contains 1,024 TinyStories passages of
64 subwords, half from each date. A 16-subword quote asks for
its source. Swap dates and score again to test every quote with
its target at both dates. This gives 8,192 trials per date.
Raw mixed search found no original targets first.
[F419](../00419-subword-datecal/README.md) showed that picking
the best candidate within the correct date could recover 15.00%.

All arms still score all 1,024 stored keys by FP64 cosine.
Only shortlist sizes and ordering change. **Raw** selects the
highest scores. **Standard** pools scores after standardization
within each date. **Balanced** reserves half the slots for the best
raw matches at each date, then sorts the selected rows by raw score.
Standard and Balanced know the candidate's date. None gets the
target date.

Compare two ways to choose from the **same** shortlist.

* **Key** uses Pair's decoded IDs to recompute the current key
  for each selected record. The best current cosine wins.
* **Literal** has the 16 input IDs. Return the first shortlisted
  record whose decoded text contains that exact sequence at any
  offset. If none matches, return the first shortlisted record.

These are simulated reads of F417's saved outputs, with no changes
to the bank. The CPU replay precomputes full score and match arrays
for the all-open controls. The shortlist is fixed before revealing
these values and the two choices use only the selected entries.
Ties in raw or refreshed scores go to the earlier bank slot.

## How many older records can compete?

Every pair of rates below gives **original / intermediate** targets.
The slot share is the percentage of all candidates written on the
intermediate date. Joint requires both the correct address and
correct decoding of all 64 subwords.

| Policy and total slots | Intermediate slots | Target shortlisted | Key first | Key joint | Literal first | Literal joint |
|---|---:|---:|---:|---:|---:|---:|
| Raw 2 | 99.99% | 0.01 / 57.57 | 0.01 / 50.15 | 0.01 / 47.30 | 0.01 / 57.36 | 0.01 / 54.31 |
| Raw 8 | 99.75% | 0.77 / 77.87 | 0.73 / 52.65 | 0.66 / 49.63 | 0.71 / 77.27 | 0.70 / 73.32 |
| Raw 32 | 97.95% | 9.75 / 91.43 | 8.19 / 51.51 | 7.62 / 48.60 | 9.47 / 90.47 | 9.08 / 85.96 |
| Raw 128 | 86.22% | 50.63 / 97.80 | 30.86 / 47.35 | 29.16 / 44.69 | 49.35 / 96.61 | 47.38 / 91.85 |
| Standard 2 | 57.14% | 14.84 / 46.63 | 13.54 / 42.54 | 12.87 / 39.93 | 14.76 / 46.34 | 14.16 / 43.77 |
| Standard 8 | 55.75% | 30.47 / 69.62 | 23.40 / 48.35 | 22.17 / 45.58 | 30.13 / 68.92 | 28.85 / 65.39 |
| Standard 32 | 53.96% | 54.48 / 86.29 | 35.06 / 46.83 | 33.22 / 44.15 | 53.75 / 85.29 | 51.49 / 81.23 |
| Standard 128 | 50.91% | 82.37 / 95.73 | 42.72 / 45.48 | 40.44 / 42.90 | 80.92 / 94.41 | 77.66 / 89.93 |
| Balanced 2 | 50.00% | 15.00 / 45.30 | 13.13 / 43.97 | 12.46 / 41.36 | 14.70 / 45.30 | 14.26 / 42.65 |
| Balanced 8 | 50.00% | 32.10 / 68.30 | 24.28 / 48.07 | 23.07 / 45.32 | 31.54 / 67.93 | 30.46 / 64.32 |
| Balanced 32 | 50.00% | 56.08 / 85.53 | 35.79 / 46.69 | 33.91 / 44.03 | 55.03 / 84.77 | 52.94 / 80.49 |
| Balanced 128 | 50.00% | 82.71 / 95.58 | 42.77 / 45.48 | 40.49 / 42.90 | 81.01 / 94.48 | 77.95 / 89.81 |

With eight Balanced slots, **1,989** original and **3,938**
intermediate targets ranked first by Key. The corresponding joint
counts were 1,890 and 3,713. Of the 8,113 unambiguous quotes,
1,987 and 3,932 ranked first. Key still missed 641 original
targets already on its shortlist. Standard with the same budget
got 1,917 and 3,961 first. Raw got 60 and 4,313. Its heavy date
preference left few opportunities for older records. It can also
outperform a full rebuild on intermediate targets by excluding
distractors from the other date.

## Registered outcome

The unchanged index got 0 and 3,711 first. Rebuilding the entire
index from decoded roots got 3,688 and 3,694. Balanced Key with
eight slots recovered **53.93%** of the original-target gain,
below the 80% goal. Even a perfect chooser could recover only
71.31% on these slots. Intermediate targets cleared the five-point
retention requirement.

Differences are points of top-one accuracy with 95% paired
percentile intervals. Use 5,000 record draws within each bank,
pairing four quotes, both dates and all methods, seed 4221.

| Balanced Key, eight slots minus comparison | Original | Intermediate |
|---|---:|---:|
| Unchanged index | +24.28 [23.06, 25.48] | +2.77 [1.98, 3.58] |
| Full rebuild | −20.74 [−21.86, −19.62] | +2.98 [2.51, 3.43] |
| Raw Key, eight | +23.55 [22.35, 24.72] | −4.58 [−5.08, −4.10] |
| Standard Key, eight | +0.88 [0.44, 1.35] | −0.28 [−0.55, 0.00] |
| Balanced Literal, eight | −7.26 [−7.91, −6.63] | −19.86 [−20.72, −19.01] |

The excess over 80% recovery was −11.74 points [−12.77, −10.72].
With 32 slots, Key recovered 79.50%, an excess of −0.22 points
[−0.99, 0.53]. With 128, it recovered 95.01%, an excess of +6.76
[6.31, 7.19]. These larger budgets are diagnostics.

## Why the literal comparison is strong

The question is a **verbatim quotation** from the answer. At
eight Balanced slots, Literal found an exact occurrence somewhere
on the shortlist on 2,623 original and 5,545 intermediate trials.
Multiple candidates matched on 30 and 32. Including fallback,
it chose the correct row 2,584 and 5,565 times. Restricting to the
8,113 unique queries gives 2,579 and 5,547. First-place success can
exceed the number of exact matches if the fallback selects a damaged
record at the right address.

Full literal search over decoded roots found some occurrence on
8,076 and 8,067 trials. It chose 8,014 and 8,005 correct addresses
(97.83% and 97.72%). Joint was 94.08% and 93.54%. Full literal
search on original text picked 8,130 of 8,192 (99.24%) at either
date including every unique quotation. These exhaustive controls
use the first matching bank slot, defaulting to slot zero. If
literal retrieval is the actual task, storing and indexing exact
text is a strong baseline. Its 64 IDs can be packed into 112 bytes
before indexing. A learned root here already takes 1,024 bytes.
A quote match does not demonstrate semantic recall.

## When does a full rebuild cost less?

Let the same writer and 1,024-record bank serve Q queries without
caching on-demand updates. For K slots, Key costs KQ decodes and
KQ re-encodes. Literal needs KQ decodes and no re-encodes. Full
key refresh needs 1,024 of each up front. All key routes still
scan the complete bank.

| Slots per query | Queries to match a full rebuild in record updates |
|---:|---:|
| 2 | 512 |
| 8 | 128 |
| 32 | 32 |
| 128 | 8 |

If the refreshed index discards its decoded records, add one
decode for each winning row. Key already has that read. Counting
decodes and encodes equally, full refresh becomes cheaper beyond
2,048 divided by (2K − 1) queries, about 137 queries for eight
slots. A cache can avoid repeated openings but introduces a storage
cost. Using cached keys in candidate selection also changes future
shortlists. The table measures logical work, excluding sorting,
writes, model changes and storage traffic. Our 4,096 queries per
bank and assignment greatly exceed every listed break-even count.

## Verification and limits

Use the F257, F417 and F419 archives and the [Makefile](Makefile).
Four tests and seven preflight groups passed. Every reference winner
matched. Displacing literal addresses by one row left zero correct.
The combined CPU replay took 5.81 seconds on a shared machine.
Fresh-process replay reproduced all arrays. A separate CPU self-review
checked 196,608 shortlists, both choices, counts, 44 intervals
and the primary decision. This reused panel tests two writing dates,
exhaustive scans and simulated candidate access. End-to-end latency,
other domains and paraphrases remain open. No further training or
closed data.

```sh
export OUT=$(mktemp -d)
make test preflight
# Inspect setup.json and record admission before scoring.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
