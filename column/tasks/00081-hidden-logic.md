# 00081 · Can readers organize nonlinear senders from scratch?

**28 December 2026** · [C90](../00090-hidden-logic/README.md) · [C86](../00086-shared-pairs/README.md)

Keep the C86 learner, budget and controls. Replace each signed XOR
sender truth by a randomly signed two-input AND, with an independent
choice of input signs. On parity any grouping worked. Here demand
may supply an important grouping cue, but flipping a relevant input
can leave the answer unchanged. This could hide an input in the
first stage, leave some sender rules tied or leave rare reader
patterns unseen.

## One change

Use C86's exact six layouts 8401–8404 and 8601–8602, including
the same walks, recipient and donor probes, reader addresses and
lotteries. Add six new layouts 9001–9006 using the same generator.
For each layout use a separate Random('logic-' + seed string).
Independently draw eight integers uniformly from 0 through 7.
A draw d gives a rare pattern floor(d/2) in ring order and sign
d mod 2. The lower bit is the indicator of that pattern XOR the
sign. This samples all eight Boolean functions with one rare output.
Each upper answer remains the XOR of two hidden lower answers two
positions apart on an eight-position ring among 24 fair bits.
Predict on 1,024 scenes, starting randomly then changing one
uniformly selected raw bit at a time.

Every method sees the same raw scenes and gets one correctness
bit per reader per scene after guessing. A reader can recover
its answer. No labels or assignments for lower cells, change
index, ring, signs, previously trained readers, earlier forecasts
or probes reach learning. Readers see all raw positions during
discovery. Supply stages, arities and candidate class. Learning a
sender from upper answer changes assumes the XOR relation, even
though the upper tables are learned.

1. Through scene 256, count raw changes coinciding with each
   reader's answer changing. At 256 take the top four, breaking
   ties by position. Request each quartet's six pairs.
2. **Demand** ranks the three partitions by the smaller demand
   count then sum, with fixed per-reader random ties. Create a
   sender once per chosen pair. **Shuffled** permutes the six
   replies within each reader and also merges equal pairs.
   **Copies** keeps Demand's choices and assigns private copies.
   **Private** takes the first random partition, no requests and
   no merging. **Direct** uses the four inputs directly, fitting
   one 16-entry table per reader from 257 through 1,024.
3. Through 512, each sender takes one change bit per scene from
   its first subscriber. On changes to the pair count mismatches
   among all five genuine two-input rules up to complement,
   including XOR. Freeze the least mistakes with C86's fixed tie
   order and orient to zero at the scene 256 pattern.
4. Through 1,024 compute each sender once and fit one four-entry
   signed vote table per reader. Predict zero before output
   training and on ties. Charge all live guesses.

## Measurement and decision

Report all layouts and the six reused and six fresh separately.
Use 512 fresh recipients and 512 independent donors per layout,
all disjoint from each other and practice within a layout. Check
cross-layout coincidences separately. At the end replace the full
message vector by a donor's, score both answers on true conflicts,
and flip each sender individually to measure on- and off-route
effects. Probes and any intermediate measurements are read-only.

Enumerate all 16 raw assignments per true quartet. Count every
exact implementation over its three partitions, genuine sender
functions up to sign and arbitrary upper tables. Also count
unreduced sign choices with pair order fixed. Compare to parity.
Give functional credit to any solution. Require the exact support,
all reader entries visited and correct answers on every assignment
for a solved reader as in C86. Separately count perfect functions
with entries filled only by the default. For wrong support check
all assignments over the union of true and selected raw positions.

Attribute the first failure to quartet discovery, an impossible
grouping, an inadequate sender fit (distinguish tied compatible
alternatives from no compatible minimum), or reader evidence.
Measure literal and sign-adjusted sender errors, true-pair recovery
and rule uniqueness on the full four-pattern domain. Keep joint
swap and intervention results even when earlier stages fail.

Record live errors every 128 scenes. Inspect discovery after 64,
128, 192, 255 and 256. Inspect sender fits at 256, 257, 288, 320,
384, 511 and 512. Score frozen outputs at 256, 257, 288, 320, 384,
511, 512, 513, 544, 576, 640, 768, 896, 1,023 and 1,024. These
diagnostics never choose a stopping time. Charge calls, reports,
pair requests, subscriptions, sender lessons and rule comparisons,
reader training, frozen entries and indices, learning state and CPU
as in C86. Separate training, ordinary serving and diagnostic work.

- Require Demand to solve all eight readers with no recipient
  errors on **each** layout. Also require every joint donor success,
  full subscription sensitivity and zero off-route response.
  Fewer than 1,800 conflicts on a layout leaves its intervention
  test inconclusive. Keep this C86 gate even with biased outputs.
- Credit a grouping advantage over Shuffled if Demand solves
  more readers and makes fewer frozen mistakes in **both** groups.
  Separately require C86's complete success and strictly fewer
  sender calls than every two-layer control on every layout to
  claim reliable savings. Ties leave that saving unresolved.
  Compare against Direct without assuming a call advantage.
- CPU only. No tuning, rewiring or extra practice. Stop for
  feedback leaks, mismatched inputs or budgets, failed independent
  reconstruction or differing evidence, scores or viewer in a
  clean repeat. Leave the closed exam sealed.
