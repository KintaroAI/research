# c/00061 · Can background correction protect a weak connection?

**Complete · 2026-12-28** · Source `c/00061` (`79751d6b`) · [Plan](../tasks/00052-noisy-links.md) · [Model](../dev/noisy_links.py) · [Reproduce](Makefile)

**Yes, when one useful signal was noisy during discovery and became
reliable afterward.** At the planned 25% observation error rate, ranking
senders within high and low activity periods (Adjusted) kept both original
inputs in **61 of 64** visible lists. Pooled association (Raw) kept both
in **none**. After copies diverged, Adjusted made **348 errors in 16,384**
live predictions and Raw made **3,552** at the same cost in pair checks.
On a fresh test without the rhythm, the counts were **204 and 5,435**.

The benefit depended on having a useful signal to find. Raw made fewer
live mistakes when the originals were hidden or when flips erased all
information from one input during discovery.

[Inspect the rankings and errors](/home/user/data/research/column/exp_00061/001_noisy_links/comparison.html) · [Summary](/home/user/data/research/column/exp_00061/001_noisy_links/summary.json) · [Scenes, scores and votes](/home/user/data/research/column/exp_00061/001_noisy_links/evidence.json) · [CPU](/home/user/data/research/column/exp_00061/001_noisy_links/cpu.json)

## What saved a prediction?

Open the viewer at **25%, seed 3201, clean reports, visible, receiver 1**.
Its answer is the AND of senders 4 and 16. Through scene 128, sender 16
and its copy 24 share the same observation errors. Raw ranked them ninth
and tenth. Two rhythm decoys, 15 and 10, took places three and four.
Adjusted put 16 and 24 in those places, keeping the true pair available.

At scene **385** the copies start varying independently. Adjusted initially
uses sender 3, a copy of 4, alongside 16. It sees two ones and predicts
one. The original 4 is off. Raw happens to get that scene right. After
14 updates Adjusted settles on the exact AND of 4 and 16. At **640** both
originals are on. Adjusted predicts one, while Raw uses 3 and 10 and
predicts zero. This receiver made 4 versus 69 live errors and 0 versus
85 on the final independent test.

## The comparison

[C34](../00034-four-links/README.md) retained both originals and both
copies in all 32 visible lists under either ranking. Its eight archived
cases, including hidden controls, reproduced exactly at zero observation
noise. We kept its seeds 3201 and 3202 and added 6101 and 6102.

- Each of eight receivers predicts AND of adjacent originals on a ring.
  During scenes 1–128, independently flip each even-indexed original
  (zero-based) and give its copy the same flipped bit. This weakens one
  input to every AND while keeping a single population for all receivers.
  The environment computes targets from clean originals first. In the
  hidden control it uses a separate inaccessible ring.
- Every 16 scenes a shared rhythm switches the probability of a one from
  1/4 to 3/4 or back. Eight decoys track it more closely at 1/32 and
  31/32. Under balanced phases the clean input has pooled covariance
  5/32 with its AND and a decoy has 15/128. Flips at probability p
  scale the former by 1−2p. They cross at 12.5%. We chose **25%** in
  [advance](../tasks/00052-noisy-links.md) so a decoy would have higher
  pooled association while the input still carried information within
  phases. Actual flips numbered 487 in 2,048 independent sensor draws.
- Each receiver predicts first, then recovers a reported target from its
  guess and one bit of correctness feedback. Use clean reports or six
  flipped reports per receiver over 640 scenes. All scoring uses clean
  truth. The receiver gets no true roles, phase, observation mask, clean
  sensor behind a flip or switch warning.
- After 128 observations the two rankings keep four of 24 senders and the ballots
  for their six pairs. Raw scores each sender by sample size times
  absolute covariance with the reported target. Adjusted sums this score
  over two groups defined by majority activity among the other 23
  senders. Lower sender ID wins a tie. The sender's copy is still part
  of that majority. The inferred group disagreed with the real phase on
  108 of 12,288 sender observations across four distinct discovery streams
  in a post-run check.
- Observation errors end at 129. Copies remain exact through 384, then
  draw independently. Score scenes 385–640 live. Also freeze after 384
  and 640 and score four open interventions without updates. The main
  frozen test uses independent fair inputs and separate copies after 640.
  Doses and feedback settings reuse the same scenes. The eight visible
  conditions per dose represent four independent seeds.

## Which inputs survived?

The planned primary comparison required strictly fewer errors in every
seed and feedback setting on live answers, on the common subset with
strict votes, and on the final independent test. **Adjusted passed against
each of Raw, Fixed, Shuffled, Open and Wide.** The mechanism also passed
its [separate tests](../tasks/00052-noisy-links.md#decision-and-stop).
Each row below covers eight lists and 2,048 answers per test. Error pairs
give Adjusted / Raw.

| Seed | Report flips | Both originals | Clear rescues | Live errors | Final fair errors |
|---|---:|---:|---:|---:|---:|
| 3201 | 0 | 8 / 0 | 8 | 25 / 416 | 0 / 638 |
| 3201 | 6 | 8 / 0 | 8 | 38 / 445 | 0 / 671 |
| 3202 | 0 | 7 / 0 | 7 | 72 / 378 | 58 / 581 |
| 3202 | 6 | 8 / 0 | 8 | 25 / 481 | 0 / 684 |
| 6101 | 0 | 7 / 0 | 7 | 82 / 390 | 87 / 657 |
| 6101 | 6 | 8 / 0 | 7 | 18 / 440 | 0 / 682 |
| 6102 | 0 | 7 / 0 | 7 | 58 / 505 | 59 / 761 |
| 6102 | 6 | 8 / 0 | 8 | 30 / 497 | 0 / 761 |

Raw lost **both** the weak original and its copy in all 64 lists. Its
fourth score always exceeded theirs by at least 0.6875. Raw kept two rhythm
decoys on 62 lists and three on the remaining two. Adjusted
took zero decoys and always had a strict gap after fourth.

In **60 clear rescues**, Raw kept the strong original, its copy and
two decoys strictly above the weak signal. Adjusted kept all four
useful senders. Over 15,360 answers on those lists the live counts
were **180 / 3,421** and the final fair counts **0 / 5,163**.
There were eight ties at Raw's cutoff overall. As an extra check,
excluding every tied cutoff leaves 54 clear rescues with 146 / 3,017
live errors and 0 / 4,549 final fair errors.

The other four lists had **168 / 131** live and **204 / 272** final fair
errors. One had three Raw decoys and Adjusted recovered the pair.
On the remaining three, unrelated originals and their copies beat the
weak input under Adjusted. All three failures occurred with clean reports.
Try **3202, receiver 4**. A distractor scored 4.328 against the weak
input's 4.315. These three lists account for **all 204** final Adjusted
errors and all its live refusal flags. Each seed supplies only one schedule of six report flips per receiver.
These data cannot establish that adding feedback noise helps.

## Costs and controls

Fixed keeps four random senders. Shuffled gives each receiver another
receiver's Adjusted list, preserving sender degrees. Open and Wide keep
all 276 pairs. All methods except Wide compute both rankings and check
a leader and one challenger on each scene. Wide skips sorting and checks
28 pairs per receiver through 128, then two. The five standard methods
have identical prediction histories through discovery.

Visible errors at 25%. Discovery covers 8,192 answers, acquisition and
live each cover 16,384, lifetime covers 40,960. The last column gives
Adjusted / control errors on the live subset where both leading table
entries gave strict votes. A demoted leader can still have a strict vote.

| Method | Both inputs / 64 | Discovery | Acquisition | Live | Lifetime | Both strict | Errors there |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adjusted | 61 | 2,266 | 253 | 348 | 2,867 | — | — |
| Raw | 0 | 2,266 | 2,511 | 3,552 | 8,329 | 16,376 | 346 / 3,549 |
| Fixed | 2 | 2,266 | 3,692 | 3,732 | 9,690 | 16,378 | 347 / 3,728 |
| Shuffled | 0 | 2,266 | 4,537 | 4,782 | 11,585 | 16,367 | 347 / 4,777 |
| Open | 64 | 2,266 | 3,344 | 3,706 | 9,316 | 14,001 | 290 / 2,861 |
| Wide | 64 | 2,190 | 1,638 | 2,557 | 6,385 | 16,202 | 342 / 2,480 |

At separation Adjusted used a copy in an exact AND on 44 lists. All
61 with access ended on the correct original pair and table. The median
time to stable recovery was 17 updates, range 0–234, counting through
the last incorrect pair or table. Open and Wide had access everywhere,
yet ended on the correct pair and table on only 18 and 36 lists.

Per condition, each standard method uses **10,240 pair checks** plus
24,576 sender count updates. Wide uses **36,864 pair checks** and no
sorter. Across all 64 conditions the training loops used 22.60, 22.64,
22.87, 22.56, 34.32 and 78.27 CPU seconds in table order. This includes
ranking and logging and excludes probes and file writes. The comparison
matches checks and ranking work among the standard methods. Wide spends
3.6 times the checks. Runtime varies.

### Frozen interventions

Visible errors at **384 → 640** per 16,384 predictions in each column.
Aligned restores perfect copies. Fair removes the rhythm. Tests share
draws across interventions and checkpoints.

| Method | Aligned rhythm | Aligned fair | Separate rhythm | Separate fair |
|---|---:|---:|---:|---:|
| Adjusted | 172 → 180 | 192 → 204 | 2,907 → 180 | 3,620 → 204 |
| Raw | 2,192 → 2,174 | 4,211 → 4,216 | 3,647 → 3,680 | 5,385 → 5,435 |
| Fixed | 3,549 → 3,546 | 4,703 → 4,713 | 4,036 → 3,964 | 5,315 → 5,169 |
| Shuffled | 4,449 → 4,561 | 4,786 → 4,905 | 4,855 → 5,092 | 5,299 → 5,456 |
| Open | 2,075 → 3,342 | 2,206 → 3,778 | 3,877 → 3,474 | 4,354 → 3,859 |
| Wide | 996 → 1,628 | 1,469 → 2,161 | 3,733 → 1,882 | 4,839 → 2,482 |

## Where the advantage ends

Observation rates outside 25% are diagnostics. Each row gives Adjusted /
Raw totals over 64 visible lists, with 16,384 answers per test.

| Observation flips | Both originals | Live errors | Final fair errors |
|---|---:|---:|---:|
| 0% | 64 / 62 | 189 / 247 | 0 / 120 |
| 12.5% | 64 / 30 | 206 / 2,083 | 0 / 2,969 |
| **25%** | **61 / 0** | **348 / 3,552** | **204 / 5,435** |
| 50% | 6 / 0 | 3,508 / 3,392 | 4,508 / 5,315 |

At zero both methods made C34's exact **105 / 8,192** live errors on
the old seeds. On new seed 6101 Raw lost one original and its copy on
receiver 8 under both feedback settings. At 12.5%, five Raw lists split
the weak original and copy by ID. At 50%, even the within-phase
association disappears in expectation. Adjusted kept six pairs and lost
the live comparison.

### Hidden targets and hypothetical refusals

Every method always predicted. Below, flags count a demoted leader or
a tied or unseen entry. Saved / lost shows the changes if the receiver
had substituted its historical majority on flagged steps. No substitution
affected any score. Each visibility condition has 16,384 live answers at 25%.

| Method | Visible flags | Saved / lost | Hidden errors | Hidden flags | Saved / lost |
|---|---:|---:|---:|---:|---:|
| Adjusted | 768 | 72 / 146 | 5,043 | 16,384 | 1,696 / 1,827 |
| Raw | 16,384 | 2,259 / 3,729 | 4,200 | 16,384 | 3,140 / 4,114 |
| Fixed | 15,630 | 1,832 / 2,939 | 4,608 | 16,384 | 2,314 / 2,880 |
| Shuffled | 16,384 | 1,781 / 2,021 | 4,972 | 16,384 | 1,569 / 1,771 |
| Open | 2,382 | 0 / 0 | 5,028 | 3,044 | 0 / 0 |
| Wide | 333 | 19 / 45 | 4,666 | 9,513 | 1,383 / 1,695 |

The rhythm predicts the probability of a hidden target. On final hidden
probes with copies separate, removing the rhythm raised Raw errors from
4,194 to 6,412 and Adjusted errors from 4,973 to 5,547.

## Reproduction and limits

CPU, Python 3.12.3, standard library. From this directory use a fresh path.

```sh
make test run verify OUT=/tmp/c61-new
```

The [plan](../tasks/00052-noisy-links.md) was committed at `1b6a7f37`
before implementation. The [Makefile](Makefile) defaults to four workers.
The first run used
`JOBS=6`. BASE points to the checksum-pinned [C34 archive](../00034-four-links/README.md#reproduction-and-limits).
If needed regenerate it per that report and pass the directory as BASE.

Self-review with an [independent recount](../dev/check_noisy_links.py).
It reverses the sensor mask, regenerates clean scenes and probes and uses
the [C32 Boolean audit](../dev/check_learned_neighbors.py) to reconstruct
the competition. It checked 64 cases, 5,636,096 pair checks, 1,966,080
live answers across all stages and 6,291,456 frozen answers. All 19 tests
passed. A [second run](/home/user/data/research/column/exp_00061/recheck.log)
with four workers matched the summary, evidence and viewer byte for byte.
[Chromium](/home/user/data/research/column/exp_00061/browser.log) checked
all 512 trial and receiver choices at 320, 768 and 1,280 pixels.
All [30 report rows](/home/user/data/research/column/exp_00061/check_report.log)
matched the verified summary. The closed exam stayed sealed.

The visible result supports correcting for shared activity when the
background can be estimated well and the weakened signal returns. Four
seeds, a fixed AND task and a supplied wiring time limit the inference.
The 256 clean scenes before separation may be essential. A next test
could keep observation flips through scene 384 and restore the input
as the copies diverge. This preserves every wiring decision and removes
the clean practice interval.
