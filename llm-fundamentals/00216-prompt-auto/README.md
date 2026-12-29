# F216 · Reopen the past when a capital letter arrives

**Negative on the combined test** · [Plan](../tasks/00204-prompt-auto.md)
· [Code](../dev/prompt_auto.py) · [Tests](../dev/test_prompt_auto.py)
· [Independent audit](../dev/audit216.py) · Source `1daa6a1b` · `exp/00216`
· [Full results](/home/user/data/research/llm-fundamentals/exp_00216/001_auto/verified.json)

**The capital triggered timely reads in every medium example.**
Local recovered 88 and 93 of 128 pairs, compared with zero without
extra reads. Waiting just one more byte reduced that to 12 and 9.
Even so, Local lost 0.02426 and 0.02992 bits per byte on ordinary
text, beyond the 0.005 allowance. Every 8K passage spent its entire
budget before the final quarter.

## Who supplies the request?

Freeze both F157 Dense models. Keep the [F212](../00212-prompt-retry/README.md)
Local and Search paths. Local sees the current causal 128-byte
block and its predecessor. Search uses the [F189](../00189-search-transfer/README.md)
selection with 32-byte tiles, four exact leaves and count-weighted
representatives.

At index i ≥ 256, an observed ASCII capital triggers a burst of
three exact queries beginning at i. Keep the usual computation
and replace the three attention outputs before projection in each
layer. Use that layer's actual previous K/V. The capital is already
in the input, so this can improve its continuation only. Skip other
starts inside the burst. Accept at most 2 ceil(log₂(i+1)) starts
by that point. Delay the same accepted starts by 1 or 64 indices
as controls, keeping the allocated work. Delay can move useful
reads past the answer. Schedule once per input, with no access
to the marked spelling or future bytes.

## Name ranking

Pairs require two complete strict preferences following two
versions of the earlier name. Both candidates supply each preceding
byte to score the next. Medium gaps span 256–511 bytes, far gaps
640+. Each set has 128 stories. Values show 1461 / 1462.
Same and different describe the two initial letters. Initial and
suffix score just those parts of the medium pair. Correct bits
is the average cost of the whole correct name. Lower is better.

| Reader | Medium | Same /85 | Different /43 | Initial | Suffix | Correct bits | Far |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 95 / 98 | 72 / 76 | 23 / 22 | 8 / 10 | 99 / 99 | 4.139 / 3.834 | 33 / 41 |
| LocalBase | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 0 | 14.772 / 15.727 | 0 / 0 |
| LocalAuto | 88 / 93 | 71 / 76 | 17 / 17 | 0 / 0 | 94 / 97 | 8.328 / 8.751 | 15 / 24 |
| LocalDelay64 | 8 / 5 | 5 / 3 | 3 / 2 | 0 / 2 | 6 / 6 | 14.643 / 16.049 | 1 / 2 |
| LocalDelay1 | 12 / 9 | 9 / 5 | 3 / 4 | 0 / 0 | 13 / 8 | 22.328 / 21.889 | 0 / 1 |
| SearchBase | 91 / 93 | 69 / 72 | 22 / 21 | 8 / 8 | 95 / 94 | 4.271 / 4.135 | 21 / 17 |
| SearchAuto | 93 / 97 | 72 / 76 | 21 / 21 | 8 / 8 | 99 / 99 | 4.134 / 3.878 | 30 / 35 |
| SearchDelay64 | 91 / 94 | 69 / 72 | 22 / 22 | 8 / 8 | 96 / 95 | 4.261 / 4.112 | 24 / 23 |
| SearchDelay1 | 91 / 94 | 69 / 73 | 22 / 21 | 8 / 8 | 96 / 96 | 4.248 / 4.078 | 28 / 25 |

Local Auto cleared the overall and different-initial floors against
F212 Late (91 and 90 overall, 14 different on each). The paired
gains versus Base were 68.75 and 72.66 percentage points with
95% lower bounds of 60.16 and 64.84. Against Delay64 they were
62.50 and 68.75 points, lower bounds 53.91 and 60.94. All
differences on the different-initial subset were positive. Use
5,000 matched story draws. The ordinary loss condition alone failed.

All 128 medium names and 105 far names got a burst exactly at
the supplied initial. None had the initial prediction itself
reopened. Of the medium pairs, 78 use Lily and Lucy, and 124
place the source within the first 256 bytes. The [late placement
test](../00217-prompt-shift/README.md) addresses that position bias.
The archive also breaks out each spelling pair, the first
distinguishing letter and the cost of the alternative name.

## Ordinary text and cost

Use the same 32 passages of 8,192 bytes as F189. Compare identical
positions in each arm. Automatic covers 2,496 of 262,144 targets.
The three offsets are the bytes predicted immediately after the
capital, then one and two steps later. Units are bits per byte.

| Reader | All | Automatic | Offset 0 | Offset 1 | Offset 2 | Remaining |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 0.75948 / 0.74983 | 0.43283 / 0.43648 | 0.41341 / 0.42482 | 0.31459 / 0.32386 | 0.57048 / 0.56077 | 0.76262 / 0.75285 |
| LocalBase | 2.95981 / 2.92126 | 2.20382 / 2.06635 | 1.91524 / 1.83048 | 2.31059 / 2.14975 | 2.38564 / 2.21880 | 2.96707 / 2.92948 |
| LocalAuto | 2.98406 / 2.95118 | 2.03131 / 1.92820 | 1.90288 / 1.61777 | 1.99230 / 2.04342 | 2.19876 / 2.12342 | 2.99322 / 2.96101 |
| LocalDelay64 | 3.01385 / 2.98862 | 2.51958 / 2.50961 | 2.04578 / 1.96974 | 2.73575 / 2.75569 | 2.77722 / 2.80341 | 3.01861 / 2.99322 |
| LocalDelay1 | 3.00832 / 2.98495 | 4.04914 / 4.95980 | 2.76417 / 2.87505 | 5.21397 / 6.73758 | 4.16928 / 5.26677 | 2.99832 / 2.96597 |
| SearchBase | 0.78947 / 0.78382 | 0.44083 / 0.44294 | 0.42692 / 0.42858 | 0.32024 / 0.32645 | 0.57533 / 0.57379 | 0.79282 / 0.78710 |
| SearchAuto | 0.78971 / 0.78369 | 0.43615 / 0.43570 | 0.41504 / 0.42211 | 0.31694 / 0.32324 | 0.57647 / 0.56175 | 0.79311 / 0.78703 |
| SearchDelay64 | 0.78961 / 0.78406 | 0.43991 / 0.44237 | 0.42570 / 0.42666 | 0.31959 / 0.32590 | 0.57443 / 0.57456 | 0.79297 / 0.78734 |
| SearchDelay1 | 0.78961 / 0.78393 | 0.44247 / 0.44132 | 0.42757 / 0.42845 | 0.32204 / 0.32939 | 0.57778 / 0.56611 | 0.79294 / 0.78722 |

Local improved on the chosen targets. The other predictions
deteriorated enough to outweigh that small fraction of the text.
The Search path changed by under 0.0003 bits per byte overall.
Counted by quarter, the 832 starts split **704, 64, 64, 0**.
The cap gives no guarantee of availability late in the input.

For each 8K input allow 26 bursts or 78 exact reads, reserving
638,976 additional score entries per layer and head. Use 8,192
byte checks and 212,992 candidate positions per sequence to find
the starts. Local already allocates 2,080,768 entries and Search
7,471,104, plus Search's construction and selection work. Retaining
all FP32 K/V in four layers costs 64 MiB per row. The batched
selection and added attention take O(n log n) work at fixed width.
The archive distinguishes useful, legal and padded reads. At 2K
for medium names, just 347 of 1,437 reads touched scored bytes
counting a shared schedule once per story.

Elapsed seconds and allocated MiB are single measurements on a
4090, including selection. Treat these as diagnostics.

| Reader | Name s | Text s | Name MiB | Text MiB |
|---|---:|---:|---:|---:|
| Dense | 1.133 / 1.099 | 0.388 / 0.371 | 280.646 / 280.646 | 170.331 / 170.331 |
| LocalBase | 0.754 / 0.755 | 0.089 / 0.089 | 296.646 / 296.646 | 178.331 / 178.331 |
| LocalAuto | 1.132 / 1.130 | 0.262 / 0.263 | 297.725 / 297.725 | 178.438 / 178.438 |
| LocalDelay64 | 1.134 / 1.130 | 0.262 / 0.263 | 297.725 / 297.725 | 178.438 / 178.438 |
| LocalDelay1 | 1.129 / 1.140 | 0.262 / 0.268 | 297.725 / 297.725 | 178.438 / 178.438 |
| SearchBase | 4.220 / 4.274 | 1.163 / 1.165 | 1276.258 / 1276.258 | 747.267 / 747.267 |
| SearchAuto | 4.596 / 4.603 | 1.273 / 1.274 | 1277.336 / 1277.336 | 747.298 / 747.298 |
| SearchDelay64 | 4.640 / 4.610 | 1.293 / 1.283 | 1277.336 / 1277.336 | 747.298 / 747.298 |
| SearchDelay1 | 4.628 / 4.608 | 1.288 / 1.292 | 1277.336 / 1277.336 | 747.298 / 747.298 |

## Verification

Eight CPU tests, F212 paired reproduction, independent schedule,
causal edits, direct attention checks, fresh scoring, the saved
array audit and the shared suite passed. Open probes only. Rebuild
on the 4090 with the F146 cache and the archived dependencies.

```sh
work=$(mktemp -d)
make OUT="$work" CACHE=/tmp/tinystories-f146 test preflight
make OUT="$work" CACHE=/tmp/tinystories-f146 run verify audit
```
