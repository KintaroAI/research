# c/00096 · Can the signals tell us which connections to add?

**Complete · 2026-12-28** · Source `c/00096` (`10a9e579`) · [Plan](../tasks/00087-unfamiliar-messages.md) · [Implementation](../dev/unfamiliar_messages.py) · [Reproduce](Makefile)

**Yes on independent scenes. On slowly changing scenes, it
took longer.** A learner with no labels or raw input addresses
recovered every useful connection from 32 independent scenes.
Across 560 eligible reader streams it made zero wrong additions.
Transfer error fell from **17.76% to 11.40%**, matching
[C91](../00091-crossed-pairs/README.md) with supplied wiring.
Choosing randomly at the same cost gave 13.64%.

At 32 scenes on one-bit walks, it found **404/560**. This
failed the primary test despite improving on all six layouts.
A useful signal only became distinguishable once three different
relevant positions had changed. This predicted **every** decision
time on these walks.

[Explore a recovery or a missed chance](/home/user/data/research/column/exp_00096/001_unfamiliar_messages/comparison.html) · [Scores](/home/user/data/research/column/exp_00096/001_unfamiliar_messages/summary.json) · [Raw evidence](/home/user/data/research/column/exp_00096/001_unfamiliar_messages/evidence.json)

## How a reader finds a new operation

Start with two frozen learners from [C86](../00086-shared-pairs/README.md).
They learned the same four-bit parity answer from different
pairs of incoming bits in 35 of 48 cases. Each old answer
uses two messages. Hide the four raw positions and randomly
reorder the four messages once per stream. Offer access to
both old two-input operations. Each reads the two wire values
it is given and returns a bit.

Try all six unordered pairs with each operation. For each
result, remember two facts in relation to each old signal
and zero. Have they ever agreed? Have they ever differed?
Compare each result of one operation with each result of
the other in the same way. Require both answers to be yes
for each comparison with the original signals and zero, and
between the two proposed results. Use the first qualifying
combination in the permuted order. If none qualifies, keep
the original two routes alone. Check independently at each
window length. No raw addresses, replay, new labels or future
task information participate.

Use 16 fresh streams per layout in each condition. Each scene
has 24 bits. Draw independently or flip one random bit per
step from a random start. Reject exact old practice and test
vectors on that layout. Repetition of local signals and
returns within walks are allowed. The old answers and learned
tables stay unchanged. This is an extra period of observation
before the task begins.

## Do the new messages help?

Freeze the wiring. Teach empty four-entry readouts for the two
original routes and the added one, if available. For every
new task, show eight distinct inputs in binary order. Predict
before receiving a correctness bit. Recover the answer and
update each readout. Prefer fewer conflicting votes and then
the older route. Test on the remaining eight inputs. Repeat
for all 12,870 subsets of eight, all three pairings and eight
nonlinear rules per pairing. These are C91's 24 functions,
reused for all 48 readers. Each condition scores 1,897,758,720
held answers per window, with substantial reuse across subsets
and streams.

| 32 scenes | No addition | Matched random | Always random | Learned | Supplied |
|---|---:|---:|---:|---:|---:|
| Independent | 17.76% | 13.64% | 13.64% | **11.40%** | 11.40% |
| Walk | 17.76% | 14.78% | 13.64% | **13.17%** | 11.40% |
| Independent, missing pairing | 36.59% | 19.62% | 19.62% | **10.42%** | 10.42% |
| Walk, missing pairing | 36.59% | 24.35% | 19.62% | **17.71%** | 10.42% |

Matched random does the same search and adds a route on exactly
the same occasions. Average uniformly over all 36 assignments,
one pair per operation. Always random adds a route even if the
test fails. On the walks it made up much of the difference
by acting on incomplete evidence. The last two rows restrict
to the 280 of 1,152 tasks for which the new pairing supplies
a missing function.

Every added route produced both intended messages, allowing
swaps and complements. None of the 208 streams per condition
where the two groupings coincided made an addition. No task
got worse when averaged over subsets. Individual choices could
hurt. On independent scenes, additions fixed 121,676,800 held
answers but lost 967,680 compared with the original two routes.
On walks they fixed 87,781,120 and lost 698,112. Live training
error fell from 30.70% to 29.10% and 29.55% respectively.

## How much observation was enough?

| Scenes | Independent found | Error | Walk found | Error | Random on same walk decisions |
|---:|---:|---:|---:|---:|---:|
| 4 | 190 | 15.60% | 3 | 17.73% | 17.74% |
| 8 | 549 | 11.52% | 18 | 17.56% | 17.63% |
| 16 | 560 | 11.40% | 138 | 16.19% | 16.74% |
| **32** | **560** | **11.40%** | **404** | **13.17%** | **14.78%** |
| 64 | 560 | 11.40% | 542 | 11.60% | 13.77% |
| 128 | 560 | 11.40% | 560 | 11.40% | 13.64% |

The primary test required correct additions, at least 90%
coverage, a two-point improvement over matched random overall,
a gain on every layout and at most one point behind supplied
wiring. Independent scenes passed. Walks missed the coverage,
overall improvement and supplied-wiring limits. The 64-scene
window passed as a diagnostic. Gains on individual layouts
at 32 ranged from 1.15 to 3.07 points for independent scenes
and 0.70 to 2.32 on walks. The first addition took a median
of five scenes and at most 14 for independent data. On walks
the median was 25 and the last came at 95.

## Why the delay is predictable here

This explanation is [retrospective](../dev/unfamiliar_coverage.py).
For example, suppose the four incoming signals are the
parities of ab, cd, ac and bd, possibly inverted. The old
answer gives abcd. Trying new pairs with the learned operations
can produce just two additional signals up to complement, ad
and bc. The detector does not need to know which wire is which.
It does depend on the scarcity of genuinely novel signals.

Ignoring complements, three independent differences describe
the four raw bits. Their seven nonconstant parity functions
are precisely the five old signals and the two missing ones.
If the observations explore all three directions then both
missing signals are distinguishable. With fewer independent
directions, each missing signal coincides with another signal,
its inverse or a constant on the observations. The gate must
stay shut. On a one-bit walk, any three distinct changes among
the four relevant positions suffice. Under uniform flips the
expected wait is 1 + 24/4 + 24/3 + 24/2 = 27 scenes, ignoring
the old-vector exclusion. [Checking the observed inputs](/home/user/data/research/column/exp_00096/posthoc.log)
predicted the exact first qualifying scene for all 1,120
eligible streams across the two conditions.

## Costs, boundaries and next test

At 32 scenes per reader, search adds 384 calls to the frozen
operations and 3,840 pair comparisons. It needs 240 binary flags,
excluding wiring, control and logging. Four existing lower
messages and two old answers must be available at each scene.
A new route adds a four-entry readout. Each training row costs
nine table calls instead of six when the route is present.
Without sharing search across future uses, this overhead is
large compared with eight labeled examples. Search happens once
per stream in the simulation. The exact comparison cached
identical voting problems up to message indexing. Scores store
sums with a factor of 36 to keep uniform averages exact.
[Resources](/home/user/data/research/column/exp_00096/001_unfamiliar_messages/resources.json)
include diagnostics and simulation.

The operations are already trained on parity and the network
is given the right two readers, their four incoming wires and
an invitation to reconnect them. This setup makes novelty a
particularly good proxy for usefulness. Test adding plausible
distractor wires. Compare rejecting duplicates alone with keeping
a small pool that competes for actual downstream corrections.
The six original layouts and 24 functions limit generalization.

## Reproduction

CPU only. Plan `c9cb0618` preceded source `c0abf02b`.
The later coverage calculation leaves all scores unchanged.
Using pinned C86 and C91 files, run here with fresh paths.

```sh
export OUT=/tmp/c96-first REPEAT=/tmp/c96-repeat
make run verify
make run verify OUT="$REPEAT"
make compare test
python3 ../dev/unfamiliar_coverage.py "$OUT"
```

All [22 tests](/home/user/data/research/column/exp_00096/tests-after.log)
passed before and after. The separate legacy import check used
the repository environment. [Self-review](../dev/check_unfamiliar_messages.py)
independently reconstructed the histories, signed comparisons,
transfer votes from subset masks and uniform controls.
The [repeat](/home/user/data/research/column/exp_00096/repeat.log)
matched the [first run](/home/user/data/research/column/exp_00096/run.log)
[byte for byte](/home/user/data/research/column/exp_00096/compare.log)
on histories, scores and viewer. The closed exam stayed sealed.

[Audit](/home/user/data/research/column/exp_00096/verify.log) · [Offline Chromium at four widths](/home/user/data/research/column/exp_00096/browser.log) · [Source hashes](/home/user/data/research/column/exp_00096/source-final.sha256) · [Result hashes](/home/user/data/research/column/exp_00096/001_unfamiliar_messages/SHA256SUMS)
