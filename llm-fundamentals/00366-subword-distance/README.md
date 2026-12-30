# F366 · Forecasting across a gap interfered with local prediction

**Negative on both tradeoffs** · [Plan](../tasks/00354-subword-distance.md)
· [Study](../dev/subword_distance.py) · [Sampling and decision](../dev/distance_probe.py)
· [Tests](../dev/test_subword_distance.py) · [Audit](../dev/audit366.py)

**Replacing half the neighbor pairs with separated examples improved
exact order across a gap from 6.27% to 7.57%, while local order
fell from 60.79% to 40.84%.** Practicing only separated fragments
gave the best interrupted orders and the worst adjacent orders.
All three continuations still copied nearly nine in ten fresh
64-ID messages in full.

## Practice one distance, test several

Continue the same [F354 Split](../00354-subword-relative/README.md)
student and its slower teacher for another 8,192 updates of 32
examples each. Give the tree two jobs. Copy the same central
64 subwords with eight random replacements, including the changes.
Separately predict a clean neighboring message from each isolated
16-ID piece, in either direction. **Near** uses four touching pieces,
**Far** hides 16 subwords between each two pieces, and **Blend** uses
16 examples of each in every batch. No distance signal reaches the
predictor. All three see the same stories but different clean words.
Far covers more of the text outside the reconstruction target.

Shuffle four pieces from each of 8,192 other open stories and
choose the most likely of 24 arrangements, as in
[F359](../00359-subword-ordering/README.md). The sentence openings
test uses 6,291 of the stories. Only the original order counts.
Each column shows whole orders correct using the student alone.

| Training | Touching | Gap 8 | Gap 16 | Gap 32 | Sentence openings |
|---|---:|---:|---:|---:|---:|
| Split before continuation | 56.63% | 6.38% | 6.18% | 5.96% | 8.77% |
| Near | **60.79%** | 6.40% | 6.27% | 5.22% | 7.42% |
| Blend | 40.84% | 7.95% | 7.57% | 7.80% | 10.27% |
| Far | 10.40% | **9.12%** | **9.13%** | **10.78%** | **13.18%** |

On the primary gap of 16, Blend gained 1.29 points over Near
[0.74, 1.87] and 1.39 over Split [0.79, 1.99]. Far gained 2.86
[2.09, 3.61] and 2.95 [2.19, 3.72]. Intervals use 5,000 paired
resamples by story. Both missed the three-point gain over Near,
10% exact order and 45% touching floors. Correct directed links were
28.94% for Blend and **29.985%** for Far, just below 30%.

On that panel, using the teacher as the target at inference gave
7.57% for Blend and 9.22% for Far. Substituting the mean forecast
for Blend gave 6.54%, borrowing forecasts from another story
5.36%, and undirected cosine 4.33%. Chance is 4.17%. Far also
reached 62.39% pairwise precedence with a gap of 32. A fragment
alone might give information about its stage in a story. Test that
shortcut [separately](../00379-subword-arrange/README.md).

## What survived the change?

Direction asks for a previous or a following fragment independently
with the same two candidates. Eight-way recognition needs the right
neighbor among eight. The noun columns use the earlier joint lookup
and intact return measure. Fresh counts exact 64-ID messages. Old
counts **individual** IDs recovered from the original F314 Eight
archive. No method recovered a single whole old message.

| Training | Direction | Eight-way | F313 nouns | F328 nouns | Fresh | Old |
|---|---:|---:|---:|---:|---:|---:|
| Split | 86.93% | 63.02% | 15.89% | 19.01% | 91.31% | 30.08% |
| Near | 86.89% | 67.31% | 18.36% | 22.66% | 90.23% | 12.83% |
| Blend | 77.24% | 55.74% | 18.23% | 22.27% | 89.60% | 11.89% |
| Far | 60.14% | 39.44% | 17.58% | 22.40% | 91.16% | 10.78% |

The 85% fresh-copy screen passed for both. Working with newly
written messages can hide the extent of compatibility loss.

## Limits and reproduction

The no-newline filter is severe. Of 396,669,190 possible starting
positions only 786,354 remained. The 262,144 distinct draws came
from 35,496 uninterrupted runs of subwords. Their median length
by sampled window was 144. Overlap left 4,595,237 unique underlying
positions among 29,360,128 sampled positions. The coverage check
reproduces the ordered draw, sums 112 plus the smaller of 112
and each successive difference between sorted starts, and counts
the runs containing at least one draw. Allowing normal paragraph
boundaries within stories would change this training distribution.
One fit and repeated open tests limit the inference.

Use source `0adb9690`, F359 and dependencies. From this folder
with a new OUT, run `make test preflight` on a 3090. An initial
slow rejection pass was stopped. A bitmap now screens the same
sequence of proposals. We also corrected a check on the initially
lagging teacher. Even with a zero student rate, the teacher moves
toward the student. Qualification verified that update against
explicit interpolation. After admission use `make run verify` with
the same paths. Fits took 395, 394 and 409 seconds for Near, Far
and Blend, excluding evaluation. Logs and data live at
`~/data/research/llm-fundamentals/exp_00366/`.

Saved checkpoints reproduced all readbacks and order scores.
The CPU audit confirmed the five panels and both negative decisions.
