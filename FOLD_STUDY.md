# How should a Transformer keep and revisit its own history?

**29 December 2026 · 19:51–21:51 Chicago time** · [Previous findings](TREE_RESEARCH.md)
· [Persistent summaries](LEARNED_SUMMARIES.md#an-append-only-tree-with-a-learning-reader)
· [Attention budget](ATTENTION_BUDGETS.md)

Start with the two frozen [F157 models](llm-fundamentals/00157-story-normalized-long/README.md).
In [F223](llm-fundamentals/00223-fold-front/README.md), Fold128
came close to Dense on distant names near the start of the prompt.
[F221](llm-fundamentals/00221-name-place/README.md) showed that adding
real preceding text could change the outcome dramatically.

1. Move the original questions late in the prompt. Check both name
   distances against the same Dense weights.
2. Move the first mention to unpredictable pages in new stories.
   Requalify Dense before interpreting failures.
3. Write completed nodes once and keep their children available.
   Check what a large merge costs and what happens when a query
   opens selected branches. Compare against moving Fold bands.
4. Use the strongest qualified controls to decide what to adapt.
   Count losses of previously correct answers alongside gains.

Keep duplicate occurrences separate. Use only open material.
The [general RAG indexing question](OPEN_QUESTIONS.md#can-rag-index-and-retrieve-a-growing-stream-in-on-log-n-total-work)
is for later.

## Findings

* [F227](llm-fundamentals/00227-fold-placement/README.md) · Fold128 kept 122 and 118 medium pairs and 83 and 78 far pairs at 1.26× Dense prompt speed. Front64 saved 22 and 31 more far pairs than Fold64 at equal slots.

* [F228](llm-fundamentals/00228-fold-scatter/README.md) · Fresh far pairs fell from 109 and 114 for Dense to 59 and 68 for Fold128. Both stayed above 120 medium pairs.

* [F229](llm-fundamentals/00229-forest-replay/README.md) · Opening three high-mass nodes cut error by 12.08% and 14.50% versus roots alone but lost to opening recent nodes by 1.68% and 0.74%.

* [F230](llm-fundamentals/00230-forest-frontier/README.md) · Recent kept 113 and 103 far pairs against Dense 106 and 103 at 1.57× prompt speed. Its last layer preserved 115 of 128 first mentions individually.

* [F232](llm-fundamentals/00232-forest-stream/README.md) · Recent used 8.75 MiB versus 64 MiB at 8K and ran at 3.67× cached Dense speed on one RTX 3090. This active-only implementation drops merged children.

* [F233](llm-fundamentals/00233-fold-depth/README.md) · Restoring Dense in layer four alone lifted 59 and 68 to 105 and 108 far pairs. Restoring the earlier three alone gave 62 and 76. Early layers mattered more for ordinary loss.

* [F231](llm-fundamentals/00231-fold-tune/README.md) · Fold128 beat continued Dense by 0.00372 and 0.00357 bits per byte. Scattered far pairs were 52 and 68 versus 101 and 116 for Dense.

* [F234](llm-fundamentals/00234-forest-window/README.md) · Recent kept 85 and 87 far pairs versus Dense 109 and 114. For the 46 names compressed during scoring it kept just 12 and 14. Window cost 0.702 and 0.556 extra bits per byte.

* [F235](llm-fundamentals/00235-deep-names/README.md) · Dense won 47 and 56 of 96 names beyond direct reads. One start missed the 48-win floor, so no tree comparison ran.

* [F236](llm-fundamentals/00236-forest-paths/README.md) · Key32 lifted 85 and 87 pairs to 109 and 110. Four paths per head alone got 108 on both starts against 109 and 114 Dense.

* [F237](llm-fundamentals/00237-forest-archive/README.md) · At 8K the host archive added 0.14% median streaming time. Fetching a leaf took 26 µs and gathering the full last layer plus one read took 2.23 ms.

* [F239](llm-fundamentals/00239-path-fidelity/README.md) · Key4 cut divergence to the full last layer from 0.08927 and 0.07709 bits to 0.01987 and 0.01108. The long-gap name test stays blocked.

* [F238](llm-fundamentals/00238-recent-tune/README.md) · After 5,000 updates Recent reached 0.75349 and 0.74420 bits per byte. Scattered far pairs fell to 81 and 85 against targets of 88 and 93.

* [F240](llm-fundamentals/00240-path-prefill/README.md) · Key4 kept 108 of 128 far pairs twice at 1.75× Dense prompt speed on the 3090. Peak memory was 1,210 and 1,222 MiB against 262 and 274.

* [F241](llm-fundamentals/00241-path-adapt/README.md) · After training, Key4 lifted 81 and 85 scattered pairs to 102 and 109. Displaced search gave 81 and 85. Shifted far pairs improved by two on each start.

* [F242](llm-fundamentals/00242-path-transfer/README.md) · Key4 got 203 and 199 of 256 pairs against Base 79 and 79, shifted starts 79 and 80, Dense 178 and 206. Gaps were 800–1,279 bytes.

* [F243](llm-fundamentals/00243-path-gate/README.md) · At 10% of eligible head queries on text and 21% on names, Peak won 106 and 104 pairs. It retained 42% and 34% of the ordinary fidelity gain.

* [F245](llm-fundamentals/00245-path-combined/README.md) · Trained Key4 got 186 and 221 of 256 pairs vs continued Dense 168 and 211. Loss was 0.00426 and 0.00377 bits/byte lower at 1.44× Dense FP32 speed.

* [F244](llm-fundamentals/00244-path-precision/README.md) · BF16 Key4 ran at 0.98× Flash Dense at 2K, 1.05× at 4K, 1.26× at 8K, 1.69× at 16K and about 2.65× at 32K. Quality was checked only at 8K.

* [F246](llm-fundamentals/00246-path-coarse/README.md) · Key4 retained 171 and 173 of 256 pairs at twice the group width. At four times it missed with 151 and 148. Key32 recovered 178 and 185.

* [F247](llm-fundamentals/00247-path-stream/README.md) · At 8K, Key4 used 40.75 MiB of persistent K/V vs Dense 64. It ran at 1.15× the matched Dense rate, short of 1.25×. Every top byte agreed with parallel Key4.

* [F248](llm-fundamentals/00248-path-deploy/README.md) · Key4 won 184 and 222 of 256 vs Dense 168 and 212. It cost 0.00437 and 0.00372 fewer bits/byte at 1.26× Flash Dense throughput. Graph pools were 256 vs 174 MiB.

* [F249](llm-fundamentals/00249-path-length/README.md) · On 128 matched stories trained Dense fell from 84 and 104 wins at 8K to zero and one at both 16K and 32K. Longer tree comparisons were withheld.

* [F250](llm-fundamentals/00250-path-order/README.md) · At 8× group width and 128 splits, Broad won 199 and 204 pairs vs Late 182 and 189. At 16× Broad retained 190 and 197.

* [F251](llm-fundamentals/00251-path-hit/README.md) · Opening only intervals touching the name preserved 123 of 124 and 119 of 121 rescues. Omitting them lost 117 rescues on each start.

* [F252](llm-fundamentals/00252-path-position/README.md) · Giving the original 8K bytes codes for positions 8K–16K raised loss from about 0.78 to 4.27 and 4.29 bits/byte. All three longer code repairs failed.

* [F253](llm-fundamentals/00253-path-descend/README.md) · Family kept 199 and 204 wins at 8× and 190 and 197 at 16×, using under 15% of Broad’s ranking slots. Keeping only the latest children missed the accuracy limit.

* [F254](llm-fundamentals/00254-path-learn/README.md) · Dense reached 3 and 6 of 128 pairs at 16K after 1,000 updates. Later-half cost fell to 2.41 and 2.23 bits/byte. Original 8K loss rose for all readers.

* [F255](llm-fundamentals/00255-path-values/README.md) · Archived keys with parent values won 131 and 131 pairs versus 203 and 199 for Key4 and 79 and 79 for Base. Exchanging final sibling values gave 50 and 30.

* [F256](llm-fundamentals/00256-path-detail/README.md) · Detail8 kept all 203 and 199 Key4 wins with zero pair changes at 13.28% of archived value bytes. This excludes the unchanged keys, live slots and workspace.
