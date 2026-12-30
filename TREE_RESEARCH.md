# Can fast local attention still recover distant details?

**29 December 2026 · five-hour study** · [Background](LONG_CONTEXT.md)
· [Prior guide](/home/user/data/research/2026-12-29-search/index.html)
· [Reading budget](ATTENTION_BUDGETS.md) · [Learned summaries](LEARNED_SUMMARIES.md)

Work from 13:47 to 18:47 Chicago time. Use the open fixtures and
new synthetic examples. Keep the closed exam sealed. Start with
one or two seeds per arm, verify the setup before committing GPU
hours, and document failures. The two GPUs can run independent
comparisons. Measure speed on the same device with no competing
jobs. The goal is a method that can predict well, reuse distant
evidence and actually save computation. Measure all three.

## Five questions

1. **Train a Tree with exceptional keys.** First qualify the original
   [8K readers](llm-fundamentals/00161-tree-long/README.md) on the
   [paired names](llm-fundamentals/00158-normalized-name/README.md).
   Then compare ordinary Dense and Tree with two means, one random
   item and the remaining mean, or one unusual item and the
   remaining mean. Check single-step cost and a short matched
   training pilot before scaling promising candidates to 100k
   updates. Target at least 1.25× Dense throughput, matching or
   lower held loss and at least 80% of the qualified Dense recall,
   with subquadratic selection and attention.
2. **Allocate detail adaptively.** At matched total slots test
   allocating exceptions to informative regions. Use fixed and
   randomly allocated alternatives. Report real computations and
   memory separately from the number of attention entries.
3. **Learn descriptions.** Find where [two difficult word
   pairs](llm-fundamentals/00194-latent-pair/README.md) go wrong.
   Try describing 64 states through eight messages and one root.
   Check loss of order, reconstruction, actual reader behavior
   and whether old summaries help after controlling for local cues.
4. **Spend a search budget.** Use the [replay framework](ATTENTION_REPLAY.md)
   to compare adaptive and fixed effort. Test the final choice in
   a reader when qualified. Include the cost of the decision and
   all retries. [High confidence](llm-fundamentals/00187-search-suffix/README.md)
   can miss confidently wrong answers.
5. **Transfer to cursor vision.** Validate the actual input path
   first. Compare memory of rare changes and their order amid
   repeated frames. Keep image restoration, attention and actual
   prediction claims separate.

## Evidence

The linked task plans define the tests and thresholds before fitting.
An ordinary prediction score alone never certifies long memory.

## Separate foreground reads and background maintenance

The user clarified the budget during the study. Treat O(n log n)
as the target for routine work over n positions at fixed width.
An exceptional full re-read is allowed. A logarithmic number of
full single-query reads over n arrivals can still fit that total
work. Recomputing a full dense prefix on every step cannot.
Restoring full attention for one saved query requires its exact
keys and values. If earlier approximations changed those states,
exact recovery can require a larger replay.

Keep arriving records available while expensive summarization
waits for spare compute. A cheap provisional index can still serve
reads. At idle time pay for a bounded number of merges, update the
index and preserve the original data or release it explicitly.
Measure peak live storage, backlog over bursts and idle periods,
age of the oldest pending record, query error, latency and the
cost of draining the queue. Compare immediate maintenance, delayed
work with equal total budget and no maintenance. Include a trace
with too little idle time. Keeping all raw entries costs space
even if no query visits them. Charge work wherever it occurs.

## Results as verified

* [F195](llm-fundamentals/00195-tree-recall/README.md) · 8K Tree kept 13 and 3 of 128 changed names at 256–511 bytes. Dense kept 95 and 98. Erased Tree gave 14 and 3.

* [F196](llm-fundamentals/00196-branch-cost/README.md) · Key reached 3.81% relative update mismatch, over the 2% gate. Dense also failed at 8K. No timing.

* [F197](llm-fundamentals/00197-summary-readout/README.md) · The new probe read 935/1,024 big cat. endings but only 344 new dog. Both scored 1,024 on the source.

* [F198](llm-fundamentals/00198-summary-recursive/README.md) · Ordered recovered 67.37% of bytes versus 24.46% for Set, with no intact 64-byte groups. Children kept 99.50%.

* [F199](llm-fundamentals/00199-branch-replay/README.md) · Deterministic Key trained at 1.68× and 1.69× Dense throughput at 8K, 3.09× at 32K. The ordinary eager control varied.

* [F200](llm-fundamentals/00200-summary-history/README.md) · Raw older states controlled 94/128 name pairs, Children 64, Ordered zero. Adding four known states gave 92 versus random zero.

* [F201](llm-fundamentals/00201-branch-pilot/README.md) · At 6k Key reached 1.249 validation bits at 1.68× Dense speed. TreeRandom got 1.313, Dense 1.821.

* [V486](visual-motor-agent/00486-cursor-memory/README.md) · The full paired vision path lost the cursor on all 572 overlap pairs per alignment when moving away without a click. Compression scores withheld.

* [V487](visual-motor-agent/00487-cursor-patches/README.md) · Adaptive six-slot memory kept both orders on 288/288 mazes, fixed 144. Full unpadded messages also fit the reserved bytes. [Viewer](/home/user/data/research/visual-motor-agent/exp_00487/comparison.html).

## Future work outside this study

* [Versioned readers and protected specialists](LEARNED_SUMMARIES.md#reading-old-memories-after-the-model-changes)
  could keep old memories usable while models continue to learn.
* [One Transformer per level](LEARNED_SUMMARIES.md#a-separate-transformer-at-each-time-scale)
  could predict larger events without seeing individual leaves.
  Also compare [coarse-to-fine generation and parallel refinement](LEARNED_SUMMARIES.md#generation-and-cooperation-between-levels).

* [F203](llm-fundamentals/00203-attention-idle/README.md) · Idle refinement moved 33.75% of modeled foreground work at 1.72× peak bytes. Plain means won on late queries.

* [F205](llm-fundamentals/00205-exception-budget/README.md) · QueryPool recovered all 64 distractor pairs versus fixed zero. Text gains were below 0.5% and Time16 won.

* [F206](llm-fundamentals/00206-attention-credit/README.md) · Disagreement met the causal allowance but raised RMS by 3.24% and 3.29%. Even the limited oracle missed steady Time8 overall.

* [F207](llm-fundamentals/00207-attention-content/README.md) · Key grouping lowered the tail. Its late aggregate error rose 1.51% and 0.44% versus chronological means.

* [V488](visual-motor-agent/00488-cursor-flash/README.md) · Median selection kept 288/288 mazes with single-frame flashes versus raw 2. Both kept zero with paired flashes. [Viewer](/home/user/data/research/visual-motor-agent/exp_00488/comparison.html).

* [F208](llm-fundamentals/00208-attention-menu/README.md) · Tuned cut head output error 3.52% and 3.38% versus Time8 at equal charged cost. Its lead over width alone was below 1%.

* [F209](llm-fundamentals/00209-attention-moments/README.md) · Two directions cut late error 3.05% and 3.10% against Time16. Even Time32 gave lower pooled error.

* [F210](llm-fundamentals/00210-span-probe/README.md) · Widening only the last layer recovered 92 and 90 pairs versus Dense 95 and 98. Ordinary loss more than tripled, with zero long pairs.

* [F212](llm-fundamentals/00212-prompt-retry/README.md) · Exact reads raised Search from 91 and 93 to 95 and 99 medium pairs. Local went from zero to 97 and 99. The request time was given.

* [F213](llm-fundamentals/00213-branch-bridge/README.md) · Bridge reached 1.1681 bits per byte at 1.69× Dense. Narrow scored 1.2811 and Local4 1.1744 at 6,000 updates.

* [F211](llm-fundamentals/00211-menu-transfer/README.md) · Giving short intervals more detail in the first two layers lost to Time8. Transferred head-specific widths gained 0.0040 and 0.0067 bits per byte.

* [F204](llm-fundamentals/00204-summary-query/README.md) · Rise recovered 16/128 with four states. Opening the first 64 states gave 87 versus Rise 40 because 120 names were on page one.

* [F215](llm-fundamentals/00215-remote-votes/README.md) · Eight count-weighted averages restored 92.92% and 89.42% of the text loss gap. Medium names survived, but just one far pair per start did.

* [F216](llm-fundamentals/00216-prompt-auto/README.md) · After an observed capital, three exact reads raised Local from zero to 88 and 93 medium pairs. Ordinary loss rose 0.024 and 0.030 bits per byte.

* [F217](llm-fundamentals/00217-prompt-shift/README.md) · With the same gaps after 6,144 extra bytes, Local Ask fell from 97 and 99 medium pairs to 11 and 23. Search alone kept 119 and 118.

* [V489](visual-motor-agent/00489-cursor-index/README.md) · All pixels survived. Paired clips used 3,845.5 bytes on average, with 26.8 bytes per random point. Most point reads tied Full. [Viewer](/home/user/data/research/visual-motor-agent/exp_00489/comparison.html).

* [F218](llm-fundamentals/00218-summary-detail/README.md) · Decoding the eight children to pick four states raised strict recall from 16 to 26. A raw scan also got 26. Knowing the address gave 92.

* [F220](llm-fundamentals/00220-fold-votes/README.md) · Fold32 improved by 0.01031 and 0.00878 bits per byte versus uniform means at identical slots. It read prompts at 2.24× Dense speed and missed the quality target.

* [F219](llm-fundamentals/00219-native-retry/README.md) · Native Key recovered 13 and 14 medium pairs. Four requested full reads reached 90 and 89 in all layers or 110 and 107 just in the last layer.

* [F221](llm-fundamentals/00221-name-place/README.md) · Dense kept 41 and 42 far pairs early, 6 and 8 with the later position codes alone, and 107 and 105 after real prefixes. Late Key kept 7 and 2.

* [F222](llm-fundamentals/00222-summary-budget/README.md) · Four disjoint spans recovered 67 of 128 crossed pairs versus 23 for the first 16 states, 26 for borrowed addresses and 29 for a single span. Eight spans got 77.

* [F224](llm-fundamentals/00224-last-retry/README.md) · After a 6,144-byte prefix the requested final layer fell from 110 and 107 medium pairs to 13 and 17. A 640-key request kept 68 and 85.

* [F202](llm-fundamentals/00202-branch-long/README.md) · Key trained at 1.68× and 1.71× Dense throughput with lower loss. It recovered 13 and 14 medium pairs versus random 4 and 4, Dense 97 and 95.

* [F223](llm-fundamentals/00223-fold-front/README.md) · Front64 improved over Fold64 by 0.01919 and 0.01959 bits per byte at 1.72× Dense prompt speed. Fold128 kept 30 and 38 far pairs against 33 and 41.

* [F225](llm-fundamentals/00225-bridge-retry/README.md) · Late Bridge got 125 and 121 medium pairs, zero far. Four full reads gave 27 and 25 medium, 36 and 25 far against Dense 107 and 105 far.

* [F226](llm-fundamentals/00226-bridge-blend/README.md) · A 10% full-read share preserved 121 and 119 medium answers, recovering only 2 and 1 far pairs. Even the swapped control lowered correct far cost.

* [F214](llm-fundamentals/00214-bridge-long/README.md) · Bridge trained at 1.70× Dense speed on the first start with 112 medium pairs versus Narrow 4. The second Bridge got 107 versus Narrow 2. Neither Bridge recovered a far pair.
