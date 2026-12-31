# F566 · Does breadth help at a fixed posting budget?

[F561](../00561-recsa-doublebank/README.md) used up to 16 addresses
for each of eight rare clues. Test how spreading the same number
of visits changes predictions on the same two histories. Preserve
the frozen comparator, the tree and the reader. No training or
closed exam.

## The search intervention

Replay all 6,144 questions from F561 against both 98,304-record
banks in the same order. The first cohort is F478, followed by
F542. Observe 96 subwords after an interruption of 96, looking
back to a stored 128, and price the next 32 one at a time.
Resumption time is supplied. Keep both trials paired.

For each question and bank compute B, the sum of the first eight
selected clue frequencies capped at 16 **per clue**. This is
exactly the posting count of F561's Mix and Sample. No address,
availability, prediction error, previous result or cohort label
enters allocation. Select positive-frequency clues in the
existing order by document frequency then term ID.

* **First16** spends B visits in rounds over the first 16 clues.
  In each round take one additional address from each nonempty
  remaining list, in clue order, stopping exactly at B. Limit
  the initial search to eight rounds.
* **First32** spends B over 32 clues in four rounds. If a query
  has so few eligible clues that the nominal rounds cannot reach
  B, finish with extra rounds through the first eight lists to
  a maximum of 16 addresses each. Apply the same fallback for
  First16. Count any such cases separately.
* **Fair16** and **Fair32** use the same budgets and rounds.
  Instead of first addresses, take ascending F561 random priority
  among each clue's retained entries. This gives a uniform sample
  per clue of the selected length. Priorities are shared across
  clues and fixed at write time. Keep stable physical address
  ties for final lexical scores.
* **All16** checks up to 16 clues with eight addresses each and
  **All32** checks up to 32 with four each. Use first addresses.
  **AllFair16** and **AllFair32** use priority order under the
  same limits. These are diagnostics at the same maximum of
  128 visits. They can spend more actual visits than B.
* **Shift** rotates Fair16 lexical nominations by 1,536 within
  each cohort and bank. Score records with the actual question.

Use the existing exact lexical rule over reached records.
Keep the fallback to earliest unused IDs if fewer than 16 unique
records were visited. Alternate the 16 lexical proposals with
F561's 16 narrow tree proposals, tree first. Skip duplicates.
Score 16 with F548 Found and read two with F546 Shared. Both
models stay frozen. Charge 729 vector comparisons, actual
posting visits, distinct raw reads, event comparisons and
fallback, index storage including reservoir priorities and
updates, comparator inputs and forecast work. Reuse verified
anchors and repeated views only for offline evaluation.

## Decisions

**Primary is Fair16 against both F561 Sample and Mix.** The
Sample comparison changes the allocation alone. The Mix
comparison also changes which addresses survive. Require at
least 120 additional sources in 16 and 60 in two, plus .0015
present and .00075 balanced extra bits saved per subword.
Require positive lower bounds on these four differences.
For missing sources allow up to .001 deterioration, lower
bound above −.002 and up to two percentage points more harmed
continuations against Recent. Also require a positive balanced
lower bound over Shift and positive balanced point gains over
Sample in both cohorts. Visits must equal B on every trial.
Keep distinct lexical reads within 110% of Sample in total.

Report the four gains and missing safeguards against full Even
and RareKeys separately. Break down both main comparisons and
both full single controls by cohort. Report all diagnostics,
source reach before and after the posting cap, the balance of
first and later reach and the change versus Wide. A point miss
is negative. Bound-only misses are inconclusive. Reuse F561's
paired 5,000 samples of 12 groups of 128 per chronological shard,
seed 5612.

## Checks

Require F561 verified and audited. Recheck document separation,
source membership, model identities, fit exclusions and absence
of complete prompts and answers in the record bank. Recover both
prior policies' exact search counts, lists, Found decisions
and Shared forecasts on at least 64 trials, both cohorts and
banks. Check future corruption, changed order, synthetic
saturation, short lists, overlap, matched visits, priority
truncation, stable ties and paired decisions. The supplied-source
pilot must retain at least .02 bits and beat rotation. Block on
failed controls. Rerun in a fresh process. Use CPU checks for
the allocation, search, nominations, forecasts from recorded
prices, accounting and paired outcomes.
