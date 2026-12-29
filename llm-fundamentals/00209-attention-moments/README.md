# F209 · Can a few moments recover what time averages miss?

**Negative for both ranks** · [Plan](../tasks/00197-attention-moments.md)
· [Reader](../dev/attention_moments.py) · [Replay](../dev/attention_moments_study.py)
· [Independent check](../dev/attention_moments_verify.py) · [Tests](../dev/test_attention_moments.py)
· Code `c0e6eb71` · `exp/00209`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00209/001_moments/verified.json)

**At 16 groups, adding two directions lowered late output error by
3.05% and 3.10%. Spending a similar amount of arithmetic on more
chronological means worked better on both starts.** Even Time32
had lower pooled error than either correction. It used slightly
less peak memory than Moment2 and took under half as long in the
CPU replay. The correction did improve some individual errors.

## How a group responds to a query

Reuse the [F178](../00178-attention-replay/README.md) Dense queries,
keys and values from two F157 starts. As in
[F203](../00203-attention-idle/README.md), read after each of 64
packets of 128 records, including the current record. Keep the last
two packets exact. Merge older packets in adjacent equal-size pairs
and discard the old raw entries. Time16 through Time128 store that
many consecutive equal-size means per remaining binary root.

Moment1 and Moment2 use 16 groups per root. For each head, estimate
one or two directions U from the first packet's 128 queries. Apply
one step of the uncentered query second moment to the mean query
and normalize. For the second direction use the last query of that
packet and remove the first component before and after the step.
Hold U fixed. Each group keeps means of K, V, projected keys z = UᵀK,
zzᵀ and zVᵀ. Merging requires only averaging those statistics.

The query gives a projected score s = (Uᵀq)ᵀz / 8. Set
b = 1 + Var(s)/2. Multiply the ordinary count-weighted vote mass
by b and add Cov(s, V)/b to its mean value. This lets a new question
favor one part of the group. The correction's norm is bounded by
1/√2 of the within-group RMS value spread. Bounding it does not
guarantee accuracy. On the strong alternating ±1 value control the
unbounded answer reached 4. Damping gave 0.235 even though dense
attention concentrated almost entirely on the positive values.

## Results

Pairs give starts 1461 / 1462. Lower is better. Validation and
Report give the pooled relative RMS error at packet ends 32–64
across 16 heads, 528 reads per start. Divide the total squared
output error by total squared dense output norm and take the square
root. Hard 132 uses the same quarter of report reads with the highest
individual Time16 relative errors for every arm. P95, P99 and Worst
are individual relative errors over all 528 late report reads.

| Method | Validation | Report | Hard 132 | P95 | P99 | Worst |
|---|---:|---:|---:|---:|---:|---:|
| Time16 | 0.21690 / 0.22498 | 0.20632 / 0.21617 | 0.38345 / 0.43417 | 0.72855 / 1.26575 | 0.93030 / 1.78869 | 1.451 / 2.169 |
| Time32 | 0.20269 / 0.21165 | 0.19372 / 0.20375 | 0.36195 / 0.41068 | 0.71248 / 1.23934 | 0.89725 / 1.77811 | 1.389 / 2.132 |
| Time64 | 0.18281 / 0.19109 | 0.17759 / 0.18770 | 0.33401 / 0.38220 | 0.68730 / 1.18369 | 0.87832 / 1.76225 | 1.267 / 2.037 |
| Time128 | 0.16016 / 0.16276 | 0.15776 / 0.16755 | 0.29218 / 0.33885 | 0.60527 / 1.11079 | 0.81088 / 1.69672 | 1.116 / 1.964 |
| Moment1 | 0.21398 / 0.22366 | 0.20441 / 0.21449 | 0.37183 / 0.42912 | 0.67312 / 1.05892 | 1.10470 / 2.41583 | 1.565 / 2.654 |
| Moment2 | 0.20949 / 0.21845 | 0.20002 / 0.20947 | 0.36574 / 0.42099 | 0.64710 / 1.15155 | 1.02812 / 2.09004 | 1.329 / 2.911 |
| Linear | 0.21517 / 0.22470 | 0.20518 / 0.21550 | 0.37282 / 0.43138 | 0.66730 / 1.14059 | 1.12678 / 2.47625 | 1.755 / 2.772 |
| ValueOnly | 0.21481 / 0.22444 | 0.20485 / 0.21531 | 0.37281 / 0.43037 | 0.67212 / 1.04225 | 1.09596 / 2.39225 | 1.533 / 2.644 |
| MassOnly | 0.21622 / 0.22450 | 0.20595 / 0.21557 | 0.38281 / 0.43346 | 0.73769 / 1.30975 | 0.95102 / 1.81905 | 1.480 / 2.199 |
| Reverse | 0.22695 / 0.23455 | 0.21598 / 0.22474 | 0.41423 / 0.46120 | 1.08282 / 2.28342 | 1.44406 / 3.31600 | 3.189 / 3.820 |
| Random | 0.21562 / 0.22379 | 0.20473 / 0.21535 | 0.38081 / 0.43305 | 0.72674 / 1.25264 | 0.91058 / 1.77717 | 1.396 / 2.167 |
| Previous | 0.21603 / 0.22586 | 0.20547 / 0.21619 | 0.37465 / 0.43555 | 0.70303 / 1.30612 | 1.11379 / 2.17611 | 1.948 / 2.642 |

Moment1 missed the required 3% gain over Time16, improving by only
0.92% / 0.78%. Moment2 cleared that threshold. At comparable total
work both needed a further 1% improvement over the stronger time
baseline. Moment1 instead had **15.10% / 14.27% more error than
Time64**. Moment2 had **26.79% / 25.02% more than Time128**.

Both passed the arithmetic test. Moment1 also kept P95 within
5% of both its baselines. Moment2 exceeded Time128 P95 by 6.91%
on 1461 and 3.67% on 1462, so it failed that check on 1461.
P95 alone would hide a problem on 1462. Relative to Time16, Moment2
reduced P95 from 1.266 to 1.152 while P99 rose from 1.789 to 2.090
and the worst error rose from 2.169 to 2.911.

### Where the change helped

Late pooled error by layer on the report passage.

| Method | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
|---|---:|---:|---:|---:|
| Time16 | 0.28799 / 0.23719 | 0.13224 / 0.14785 | 0.20176 / 0.21491 | 0.23646 / 0.25010 |
| Time32 | 0.28263 / 0.23221 | 0.13298 / 0.14773 | 0.18332 / 0.19657 | 0.22185 / 0.23678 |
| Time64 | 0.27095 / 0.22112 | 0.13273 / 0.14652 | 0.15901 / 0.17270 | 0.20409 / 0.22017 |
| Time128 | 0.24390 / 0.19779 | 0.13093 / 0.14212 | 0.13525 / 0.14898 | 0.17933 / 0.19566 |
| Moment1 | 0.24177 / 0.20447 | 0.14280 / 0.15710 | 0.20118 / 0.21485 | 0.23435 / 0.24627 |
| Moment2 | 0.23727 / 0.20803 | 0.13219 / 0.14459 | 0.19841 / 0.20990 | 0.23086 / 0.24304 |
| Linear | 0.24366 / 0.20623 | 0.14148 / 0.15656 | 0.20206 / 0.21570 | 0.23575 / 0.24802 |
| ValueOnly | 0.23981 / 0.20533 | 0.14062 / 0.15572 | 0.20205 / 0.21570 | 0.23574 / 0.24800 |
| MassOnly | 0.29302 / 0.24146 | 0.13348 / 0.14871 | 0.20088 / 0.21406 | 0.23516 / 0.24847 |
| Reverse | 0.41558 / 0.34107 | 0.13194 / 0.15080 | 0.20116 / 0.21404 | 0.23885 / 0.25468 |
| Random | 0.28724 / 0.23583 | 0.13120 / 0.14621 | 0.19937 / 0.21457 | 0.23512 / 0.24919 |
| Previous | 0.24766 / 0.22302 | 0.14502 / 0.15876 | 0.20091 / 0.21424 | 0.23548 / 0.24818 |

Moment2 captured 20.32% / 20.17% of late query energy on average,
measured as the fraction of squared query length in U. The first
layer gave 40.48% / 40.44% and the fourth 6.33% / 6.41%.
The largest error reduction against Time16 was in layer one. The
last two layers benefited more from additional time groups.

Each entry below identifies the layer, head and prefix length of
the largest individual report error.

| Method | Worst 1461 | Worst 1462 |
|---|---:|---:|
| Time16 | 1 / 4 / 8064 | 1 / 1 / 5248 |
| Time32 | 1 / 4 / 8064 | 1 / 1 / 5248 |
| Time64 | 1 / 4 / 8064 | 1 / 1 / 5120 |
| Time128 | 1 / 4 / 6912 | 1 / 1 / 5120 |
| Moment1 | 1 / 4 / 8064 | 1 / 1 / 4736 |
| Moment2 | 1 / 4 / 8064 | 1 / 1 / 6784 |

### What did the correction use?

Linear removes damping and mass adjustment. ValueOnly keeps the
damped value correction alone. MassOnly changes only the vote mass.
Reverse flips the covariance sign. Random draws one unit direction
per head. Previous uses the preceding packet's query for the
correction while retaining the current query everywhere else.

Moment1 beat each one-direction control on pooled late error.
Its advantage over Random was just 0.16% / 0.40%, and over Previous
0.51% / 0.79%. Reversing the correction hurt both starts. The mean
absolute change in the projected query coefficient between packets
was 0.101 / 0.138. Moment1 captured 15.16% / 14.86% of query energy.
Its median within-group projected score variance was 0.010 / 0.014.
Only 0.41% / 0.17% of the 29,440 late group votes per start had
variance above one. For Moment2 these medians were 0.032 / 0.036
and the fractions were 0.53% / 0.40%.

## Work, memory and timing

Totals are per head for all 64 packet arrivals and reads. Each
stream constructs 62 leaves, performs 57 merges and visits 186
roots. Build includes calibration, leaf construction and merges.
Read includes the exact local window, mean votes, query projections
and corrections. M counts millions of modeled scalar operations,
charging one for an add, multiply, divide, square root, log or
exponential. A Time128 leaf copies its input. It still incurs
storage and traffic.

| Method | Votes | Build M | Read M | Total M | Peak bytes | Traffic MiB |
|---|---:|---:|---:|---:|---:|---:|
| Time16 | 19,232 | 1.249 | 5.009 | 6.259 | 444,928 | 22.38 |
| Time32 | 22,208 | 1.483 | 5.783 | 7.266 | 559,616 | 28.92 |
| Time64 | 28,160 | 1.950 | 7.331 | 9.280 | 788,992 | 42.02 |
| Time128 | 40,064 | 1.868 | 10.422 | 12.289 | 1,247,744 | 68.20 |
| Moment1 | 19,232 | 3.458 | 5.619 | 9.077 | 506,136 | 25.78 |
| Moment2 | 19,232 | 5.695 | 6.225 | 11.920 | 568,640 | 29.26 |
| Linear | 19,232 | 3.458 | 5.604 | 9.062 | 506,136 | 25.78 |
| ValueOnly | 19,232 | 3.458 | 5.613 | 9.071 | 506,136 | 25.78 |
| MassOnly | 19,232 | 3.458 | 5.038 | 8.497 | 506,136 | 24.33 |
| Reverse | 19,232 | 3.458 | 5.619 | 9.077 | 506,136 | 25.78 |
| Random | 19,232 | 3.417 | 5.619 | 9.036 | 506,136 | 25.75 |
| Previous | 19,232 | 3.458 | 5.619 | 9.077 | 506,136 | 25.78 |

Moment1 and Moment2 each adjust 2,976 group votes and test each
variance against zero. Their one-time calibration costs 40,960 and
74,238 units, including access to the first packet's queries in
the traffic estimate. Random takes 64 normal draws separately.
The modeled read work was 2.84% below Time32 for Moment1 and
15.08% below Time64 for Moment2. Even against these smaller
read-work comparators the late errors were higher by 5.52% /
5.27% and 12.63% / 11.59%, respectively.

Traffic sums logical input, node and query transfers. It includes
4 MiB of raw writes per head and 32 KiB of additional calibration
queries for the fitted directions. Peak live bytes count FP32 raw
pairs, FP64 summaries, overlapping carry inputs and output, the
directions and explicit workspace. Excluded are fixtures, answer
logs, Python objects, allocator overhead and transient library
buffers. These are numerical payload estimates. At fixed width the
index uses linear total maintenance and logarithmically many live
roots and visits per ordinary read.

Single-threaded NumPy times for the report passage. Milliseconds
are mean totals per head. Microseconds are individual packet times
for construction and reading combined. Policy order rotated by head.

| Method | Build ms | Read ms | Total ms | Median µs | P95 µs |
|---|---:|---:|---:|---:|---:|
| Time16 | 3.00 / 2.99 | 6.68 / 6.68 | 9.69 / 9.67 | 151.9 / 152.3 | 190.9 / 187.4 |
| Time32 | 3.24 / 3.21 | 6.75 / 6.77 | 9.99 / 9.98 | 156.6 / 156.8 | 201.1 / 200.4 |
| Time64 | 3.79 / 3.82 | 7.09 / 7.08 | 10.88 / 10.90 | 170.8 / 170.7 | 230.2 / 230.6 |
| Time128 | 3.29 / 3.28 | 7.73 / 7.69 | 11.02 / 10.97 | 175.4 / 174.3 | 256.4 / 254.7 |
| Moment1 | 5.42 / 5.43 | 13.44 / 13.45 | 18.85 / 18.88 | 297.7 / 297.7 | 379.9 / 389.5 |
| Moment2 | 6.56 / 6.60 | 15.33 / 15.29 | 21.88 / 21.89 | 343.4 / 344.1 | 456.5 / 456.1 |

The arithmetic proxy does not capture the overhead of many small
array operations. Moment2 spent less modeled work than Time128 and
used 54% less peak numerical storage, yet took about twice as long.

## Verification and limits

Eleven synthetic tests, the shared suite and [admission](/home/user/data/research/llm-fundamentals/exp_00209/001_moments/setup.json)
passed. Time16 exactly reproduced F203. Suffix edits changed no
earlier answers. Dense replay differed from the native output by at
most 2.45e−6. A [separate calculation](/home/user/data/research/llm-fundamentals/exp_00209/001_moments/audit.json)
used centered covariances on raw ranges and checked 12,288 outputs
per passage and start. Maximum discrepancy was below 3.17e−14.
It also checked the costs, timing coverage and decisions.

Both starts saw the same two previously studied passages. The
directions came from the first packet only. Other choices of basis
or update schedule remain open. Each head saw frozen dense inputs.
Changes never propagated into later queries or model predictions.
This measures attention output error only. No training or closed exam.

```sh
work=$(mktemp -d)
make OUT="$work" test preflight
# Check admission before continuing.
make OUT="$work" run verify
```
