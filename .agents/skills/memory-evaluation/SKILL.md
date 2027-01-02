---
name: memory-evaluation
description: Run or extend this repo’s open associative memory suite. Use for cue-based retrieval, changing facts, linked evidence, implicit constraints or evaluating a reader on retrieved passages. Use separate tests for weight retention or attention replay.
---

# Evaluate associative memory

From the repository root use `./memory-eval list`, then `./memory-eval check`.
Read the [guide](../../../MEMORY_EVAL.md) and the [F611 reference](../../../llm-fundamentals/00611-associative-memory/README.md).
If asked only to explain existing results, use the reference directly.

* For [flat E5 and its two summary trees](../../../MEMORY_EVAL.md#use-the-frozen-e5-reference)
  use the same cached passage windows and matched inputs. Separate retained and
  new successes. Count internal comparisons, distinct terminal source addresses,
  encoder time and rebuilding. [F612](../../../llm-fundamentals/00612-e5-retrieval/README.md)
  and [F613](../../../llm-fundamentals/00613-e5-tree/README.md) include the controls.
  Use [F614](../../../llm-fundamentals/00614-e5-pairs/README.md) for one summary
  per disjoint pair. Freeze pair membership before adding an upper level.
  Check how many groups have only one child.
  For short windows use [F615](../../../llm-fundamentals/00615-e5-short/README.md).
  For direct four-window encodings follow [F616 setup](../../../MEMORY_EVAL.md#run-three-levels-with-direct-abcd-summaries).
  Record both cache hashes. Compare to the matched short pairs, confirm
  full opening preserves rankings and count the first stage where each
  required address disappears. Distinguish a surviving source from a
  surviving window. For [F617 child-only parents](../../../MEMORY_EVAL.md#compare-direct-and-recursive-parents)
  verify the learned checkpoint and compare fit to the direct parent,
  selected groups, surviving best windows and complete retrieval separately.
  For [F618 four levels](../../../MEMORY_EVAL.md#compare-three-and-four-levels)
  set `E5_CACHE` for both short-window trees and `E5_LONG` for the
  original scan. Check full opening against F617 and separate vector
  comparisons from cached latency and the cost of rebuilding the tree.
  For [F619 trained summaries](../../../MEMORY_EVAL.md#compare-retrieval-trained-summaries)
  verify the frozen checkpoint hashes. Compare one vector with A and
  two vectors with D0. Separate recall at each trained merge, the first
  unseen merge, and the final ranking. Count both slots in the budget.
  Check that unmerged passages and learned summaries have comparable
  scores on histories with partial groups.
  For [F620 geometry](../../../MEMORY_EVAL.md#diagnose-collapse-and-score-drift),
  match vector counts across depths and center within each history.
  Separate spread, effective dimension, common score shifts and ranking changes.
  For [F621 mixed depths](../../../MEMORY_EVAL.md#compare-mixed-depths-and-alignment),
  replay both controls and check singleton margins against the actual
  search path. Distinguish winning a level from reaching the final four.
  For [F622](../../../MEMORY_EVAL.md#isolate-the-final-pair-selection), keep learned
  pairs inside the quartet computation. Test a change in selection by
  verifying the identities of surviving windows at all earlier cuts.
  For [F623](../../../MEMORY_EVAL.md#spend-the-same-search-budget-at-different-depths)
  check actual reads and recovery within the final four separately from
  recovered candidates. Compare specific flat successes at both window sizes.
  For [F624](../../../MEMORY_EVAL.md#test-logarithmic-insertion-and-lookup)
  require disjoint article controls. Test older root handles and current
  search separately. Count pending roots, comparisons per merge and bytes.
  For [F625](../../../MEMORY_EVAL.md#predict-a-missing-paragraph-embedding)
  exclude hidden paragraphs before grouping. Check independent depths,
  live retrieval and same-article displacement separately.
  For [F626](../../../MEMORY_EVAL.md#follow-a-title-from-a-retrieved-passage)
  qualify exclusive switches, compare against question cues and match
  both the number of promotions and which records they displace.
  For [F627](../../../MEMORY_EVAL.md#read-an-e5-transfer-with-frozen-qwen)
  keep training, pilot and test name pairs disjoint. Treat each
  later question as a separately qualified use of the stored event.
  For [F628](../../../MEMORY_EVAL.md#intervene-on-a-generated-intermediate)
  the original text gate failed. Use the stopped pilot to check
  display order before attributing an error to memory.
  For [F629](../../../MEMORY_EVAL.md#ask-about-the-generated-name)
  preserve both generated token occurrences in the control.
  Report both answers correct separately from city-only accuracy.
  For [F630](../../../MEMORY_EVAL.md#compare-internal-direction-with-actual-answers)
  require actual role decisions after the hidden-state checks.
  Keep the damaged training objective separate from damaged events.
  For [F631](../../../MEMORY_EVAL.md#compare-indexed-rag-with-online-trees)
  count native insert and search comparisons. Retain the exact scan
  and verify old requests using saved graph versions.
  For [F632](../../../MEMORY_EVAL.md#test-equal-work-after-moving-targets)
  verify equal total and leaf dots, per-order ties and paired survival
  on the very same targets. Include repeated scoring in the budget.
  For [F633](../../../MEMORY_EVAL.md#allocate-one-extra-search-in-a-pair)
  verify permission masks before using correctness, then check
  matched cost, expected random wins and placement changes.
  For [F634](../../../MEMORY_EVAL.md#compress-passage-vectors)
  test every stored representation against the original hits and
  charge all dictionaries. Separate a decoded scan from reranking.
  For [F635](../../../MEMORY_EVAL.md#read-a-compressed-transfer)
  check exact actor reversals and panel retention on decoded bytes.
  A retrieval pass and distinct codes do not qualify a reader.
  For [F636](../../../MEMORY_EVAL.md#check-compatibility-after-reader-updates)
  require real acquisition before interpreting old outputs. Reload
  the frozen version and check identical scores on archived keys.
  For [F637](../../../MEMORY_EVAL.md#preserve-a-fixed-readout-with-old-activation-statistics)
  verify that saved activity statistics reproduce the old penalty
  and compare with unprotected and diagonal fits.
  For [F638](../../../MEMORY_EVAL.md#read-the-stored-words-with-one-shared-vocabulary)
  decode before the question. Compare the same map with continuous
  input, pooled vocabulary and deliberately rotated names.
  For [F639](../../../MEMORY_EVAL.md#bound-an-index-during-construction-too)
  separate search from link maintenance. Verify every charged operation,
  including writes, and replay stored edges before trusting a hard cap.
  For [F640](../../../MEMORY_EVAL.md#move-the-same-targets-to-a-different-position)
  check exact rankings after remapping and compare the identities of
  retained successes across all placements.
  For [F641](../../../MEMORY_EVAL.md#detect-shared-token-embeddings-before-testing-a-reader)
  verify token ID and actual input bytes separately. Reproduce the
  four failed self-matches before changing any representation.
  For [F642](../../../MEMORY_EVAL.md#check-whether-graph-connectivity-changes-actual-recall)
  require improved common hits. Separate zero incoming degree,
  actual traversal and evidence recall.
  For [F643](../../../MEMORY_EVAL.md#test-the-teacher-and-the-small-fit-before-transfer)
  verify cached teacher logits including tensor layout. Stop at
  failed acquisition before measuring transfer.
  For [F644](../../../MEMORY_EVAL.md#check-reader-behavior-and-cosine-margins-independently)
  distinguish a correct winner from a well-separated winner.
  Keep failed margin thresholds visible.
  For [F645](../../../MEMORY_EVAL.md#separate-the-benefit-of-another-read-from-the-route-it-takes)
  compare returning a new link with a second independent source.
  Charge title scans and bytes. Count different sets and lost evidence.
  For [F646](../../../MEMORY_EVAL.md#vary-a-detail-that-should-leave-the-answer-unchanged)
  reproduce optimizer state and the original learning curve. Check
  known pairs on different colors before changing actors or wording.
  For [F647](../../../MEMORY_EVAL.md#cross-name-and-verb-groups-before-claiming-composition)
  preserve ambiguous close classes, compare exact contenders and
  check the whole vocabulary before testing crossed combinations.
  For [F648](../../../MEMORY_EVAL.md#compare-variation-in-training-against-the-original-condition)
  report held-color gains and the original skill together. Compare
  solved identities across fixed checkpoints.
  For [F649](../../../MEMORY_EVAL.md#keep-already-explored-results-out-of-the-waiting-list)
  require an identical original trace before extending a walk. Check
  equal-score priorities and all-order intersections separately.
  For [F650](../../../MEMORY_EVAL.md#separate-lost-identity-from-changed-action-words)
  set each repair once per address before reading queries. Check name
  errors by slot and distinguish oracle choices from deployed ones.
  For [F651](../../../MEMORY_EVAL.md#preserve-actor-cues-with-a-second-path-to-the-output)
  require the original protected solve and separate preparation of the
  old statistic. Check discrete and continuous actors in the same surroundings.
  For [F652](../../../MEMORY_EVAL.md#compare-deferring-a-link-to-reordering-the-same-neighbors)
  verify a within-list reorder changes only the final partial list.
  Separate the retained-hit floor from the intersection by query.
  For [F653](../../../MEMORY_EVAL.md#check-all-candidates-before-compressing-a-fixed-name-readout)
  keep the full choice test distinct from the small fixed matrix. Verify
  score ordering including coefficient rounding and top two logits.
  For [F654](../../../MEMORY_EVAL.md#verify-persistence-on-the-same-cases)
  compare continuation checkpoints by exact panel identity. Check the full
  optimizer reload, roles and data phase before counting retained panels.
  For [F655](../../../MEMORY_EVAL.md#track-a-changing-full-search-reference)
  match eligibility at every size. Use immutable graphs saved before
  later writes and count edge inspections beyond similarity scores.
  For [F656](../../../MEMORY_EVAL.md#combine-people-from-different-updates)
  verify literal pair disjointness and all vocabulary exposures. Compare
  changed and invariant answers, with the exact same memory address policy.
  In [F657](../../../MEMORY_EVAL.md#separate-tree-construction-from-cuts)
  check all eight paths, identical prefixes and attribution additivity.
  Charge offline all-node tables separately from reachable scores.
  For [F658](../../../MEMORY_EVAL.md#check-a-compressed-graph)
  keep the raw exact denominator through all four cells. Require a
  standalone byte-identical restore before counting storage savings.
  For [F659](../../../MEMORY_EVAL.md#identify-what-prevents-a-second-repair)
  pin the two readable passages. Distinguish changing a slot from
  changing the offered title and report new failures on intact cases.
  For [F660](../../../MEMORY_EVAL.md#withhold-pairings-within-a-familiar-cast)
  replay the practiced pair grid, then check the subset excluded even
  from normalization. Count wrong partners and ties separately.
  In [F661](../../../MEMORY_EVAL.md#stress-compact-keys-with-placement)
  qualify the old placement maps and raw graph orders. Rebuild each
  new graph, verify stored key bytes and separate exact coding losses.
  For [F662](../../../MEMORY_EVAL.md#recover-an-event-from-a-cue)
  keep local IDs shuffled. Preserve the same reader prompt at every
  selected address. Require the cue alone to be ambiguous across pools.
  For [F663](../../../MEMORY_EVAL.md#compare-six-bit-graph-storage-and-live-allocation)
  inspect the raw, four-bit and six-bit identities. Keep the deployed
  image and expanded native allocation as separate quantities.
  For [F664](../../../MEMORY_EVAL.md#vary-partners) distinguish a
  familiar name, a correct participant and a correct role.
  For [F665](../../../MEMORY_EVAL.md#check-the-known-side-of-a-cue)
  freeze candidate choices before revealing requested-role answers.
  For [F666](../../../MEMORY_EVAL.md#remove-the-source) match archive
  sizes and expose neither the deleted source nor the condition.
  For [F667](../../../MEMORY_EVAL.md#verify-a-second-detail) change
  only the added cue and measure its accuracy before interpreting rejection.
* For [single event fidelity](../../../MEMORY_EVAL.md#check-one-event-summary-before-search)
  score role recovery separately from search. Move the cut, check actual word
  occurrences and test two simultaneous events. F674 provides a frozen baseline.
* For [overlap from text to summaries](../../../MEMORY_EVAL.md#check-overlapping-summaries),
  count coverage, proposals and ranking. Compare the F676 source-position rule
  to a flat scan. Test genuine repetitions and multiple paths to the same evidence.
* Choose a failure to expose. Try `./memory-eval run bridges --system notebook --system recent`
  for indirect cues, `revisions` for time and missing evidence, or `chains` for partial matches.
  Use `nolima-fixed` for stable prefixes. Host words confounded the first NoLiMa panel.
  The default `run` is a small open smoke test. Keep public adaptations separate.
* For a new method use [the example](../../../llm-fundamentals/dev/memory_eval/example.py)
  and repeat `--system notebook --system PATH.py` on identical histories. Specify the reader,
  record budget, seed, sizes and fresh output folder. For public data check the pinned files
  with `./memory-eval check --sources ~/data/research/memory-eval/sources`.
* For answer claims first test that reader with `--system oracle` and `--system empty`.
  Supply sufficient k for the oracle. Stop attributing failures to retrieval if the
  reader cannot answer from the right sources. A correct unsupported guess is possible.
* Report All@k beside Any@k, eligible counts, over-budget cases, missing evidence,
  answer coverage, returned bytes, reads, storage and latency. Compare the same input
  digest and depth. Use `./memory-eval compare OUT BASELINE CANDIDATE --json` to find
  changed cases. Inspect rankings at the actual cutoff. Do not pool tasks.
* Hand off the exact command, revision, input digest, report path, limits and failed checks.
  Give subagents different output folders. Keep the closed exam sealed.
