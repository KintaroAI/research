# F00120 · Is a stable spelling map enough to explain a change?

**Complete · 28 December 2026** · Source `exp/00120` (`a0e43e5e`) · [Plan](../tasks/00108-map-residual.md) · [Experiment](../dev/map_residual.py) · [Reproduce](Makefile)

**A large gain can hide a second problem.** We exchanged r and s
throughout, also reversing the words of every fourth passage.
A small learned table correctly identified the letter swap in
all 16 cases. Applying it saved **1.05974 bits per character**
on average on new text. The same stories still cost **1.32454**
more than their ordinary versions.

A check against earlier ordinary text identified all 16 partial
repairs, while accepting all 48 exact repairs. A simple fixed
threshold worked equally well. The extra statistical allowance
did nothing here. Rejecting the map altogether also gave up its
large partial benefit. The useful distinction is whether to
**keep learning after a repair**.

[Explore every decision](/home/user/data/research/llm-fundamentals/exp_00120/001_residual/comparison.html) · [Scores and maps](/home/user/data/research/llm-fundamentals/exp_00120/001_residual/summary.json) · [Per-passage losses](/home/user/data/research/llm-fundamentals/exp_00120/001_residual/)

## One small test before releasing capacity

[F117](../00117-shared-spelling/README.md) continued training
through a reversible change. Here freeze [F111 Most](../00111-one-learner/README.md)
after 32,768 ordinary GPT-3.5 stories. SG first learned Shakespeare
then GPT-4 stories. GS had the reverse order. Use seed 2701.
Neither order gets the original bank. Both get a candidate start
time. This isolates the decision about the letter table.

Use eight windows per order, 1,024 real passages per window.
Each begins with 256 ordinary passages to estimate previous loss.
Apply one of seven conditions to the following 768. Reset to
the same frozen parent for each condition and window.

1. **Discover on 160.** Use the same one-pass AdamW training
   at 0.01 as F117 on a 27 by 27 map of the tied embedding.
   Only the table can change. Each row's highest weight must
   select the same symbol at 128, 144 and 160 updates. Require
   a nonidentity permutation that restores the original text
   when applied twice. Relabel inputs and targets. Keep all
   256 logits. Use identity on rejection.
2. **Confirm on 256.** Compare raw and proposed forecasts on
   the same incoming passages. No access to ordinary versions.
   Freeze the acceptance decision here.
3. **Test on 352.** Measure both readings and the decision on
   fresh incoming passages. Only now also score their ordinary
   versions for comparison. Score the last 96 targets per
   passage given the true preceding characters.

The three clean conditions were i/o, r/s and both at once.
Use ordinary passages, reversing all words and the partial
repair above as negative controls. For reversal, reverse words
in the original normalized story and then crop. Partial changes
apply r/s even on reversed passages. Test j/q separately as a
rare exchange. Every condition reuses the same original stories.

## Decisions

**Stable** accepts a qualifying map. **Gain** also requires
a saving of 0.03 bits per character over raw on confirmation.
**Fixed** additionally requires confirmation loss after mapping
to be within +0.03 of the earlier ordinary mean. **Residual**
allows twice the estimated standard error of the difference
on top of that 0.03. Use the two sample variances, each divided
by 256, then take the square root of their sum. This is a
heuristic allowance for noisy samples.

| Rule | Exact clean out of 48 | False accepts out of 48 | Rare accepted out of 16 | Useful repairs declined |
|---|---:|---:|---:|---:|
| Stable | 48 | 16 | 0 | 0 |
| Gain | 48 | 16 | 0 | 0 |
| Fixed | 48 | 0 | 0 | 16 |
| Residual | 48 | 0 | 0 | 16 |

Both orders passed the Residual criteria separately. Each
accepted 24/24 exact maps, rejected all 24 controls and removed
eight false accepts relative to Gain. Here false means treating
a partial repair as sufficient. No accepted map ever increased
the average loss of an unseen window compared with raw.

| Condition | Mean gain on confirmation | Mean remaining gap on confirmation | Gain on unseen text | Remaining gap on unseen text |
|---|---:|---:|---:|---:|
| Ordinary | 0 | 0.00635 | 0 | 0 |
| i/o | 1.45622 | 0.00635 | 1.47546 | 0 |
| r/s | 1.30952 | 0.00635 | 1.30730 | 0 |
| Both | 2.42551 | 0.00635 | 2.43814 | 0 |
| Reverse | 0 | 5.28103 | 0 | 5.29050 |
| Partial | 1.06716 | 1.33295 | 1.05974 | 1.32454 |
| j/q | 0 | 0.02638 | 0 | 0.02092 |

The last table scores proposed readings, including identity
fallback. Confirmation gaps use different earlier text. Unseen
gaps use paired ordinary versions. For every exact accepted
swap the mapped losses matched ordinary on every unseen
passage. A frozen body and the exact inverse make this automatic.
No j/q trial discovered the swap. Every trial settled on identity.
The largest untouched j/q cost was 0.02931, below the 0.03 bar.
No reversal trial produced a stable permutation.

**Wide separation.** The largest clean confirmation gap was
0.02600. The smallest partial one was 1.29842. Even the adaptive
allowance of 0.28675–0.29591 on partial changes left at least
0.98082 beyond the cutoff. Test weaker or less frequent changes
before trusting a threshold near its boundary. This result alone
cannot show that separate training is necessary.

## Data, cost and checks

No body optimization, routing by source, replay or closed exam.
Draw from F109's practice stream after 32,768. Screen every
rendition, including reversed r/s before assigning its schedule,
against earlier ordinary H practice, open probes and retained
rows for shared 48-byte substrings. Skip eight rows and retain
8,192. The original and changed versions of one passage belong
to the same split. These windows are local tests on the same
underlying source and checkpoint families as earlier work.

Each candidate uses 160 table updates on 20,480 targets. A
frozen parent has 562,176 weights. Its temporary working copy
plus 729 coefficients and two moments adds 2,257,452 bytes
at four bytes per value, excluding gradients and buffers.
Confirmation uses up to 65,536 targets across two readings.
All rules use these forecasts, and the reference also costs
32,768 targets when uncached. Fixed and Residual need only
aggregate statistics beyond Gain. Test counterparts are
separate diagnostics.

Plan `04e10000` preceded implementation. From here run
`make run verify`, then repeat with BASE and SINGLE pointing
to the reproduced F109 and F111 archives and OUT to a fresh
directory. Use `make compare REPEAT=...` from the first run.
CPU only with four workers and one PyTorch thread each.
[Self-review](../dev/verify_residual.py) checks source order,
exclusions, model and optimizer hashes, the three map readings,
every decision and held comparison, and sampled predictions in
double precision.

[Run](/home/user/data/research/llm-fundamentals/exp_00120/run.log) · [Verification](/home/user/data/research/llm-fundamentals/exp_00120/full.log) · [Diagnostic ranges](/home/user/data/research/llm-fundamentals/exp_00120/metrics.log) · [Source hashes](/home/user/data/research/llm-fundamentals/exp_00120/source.sha256)

The [repeat](/home/user/data/research/llm-fundamentals/exp_00120/compare.log)
matched all 131 logical files, including every array and the
offline page. All [eight tests](/home/user/data/research/llm-fundamentals/exp_00120/tests-after.log)
passed before and after. [Offline Chromium](/home/user/data/research/llm-fundamentals/exp_00120/browser.log)
checked 448 choices at each of six widths.
[Result hashes](/home/user/data/research/llm-fundamentals/exp_00120/results.sha256).
