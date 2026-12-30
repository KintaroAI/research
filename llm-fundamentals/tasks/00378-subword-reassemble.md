# F390 · Can two levels cooperate when the grouping itself is missing?

[F373](../00373-subword-scales/README.md) trains the same directional
forecasts at 16 and 32 subwords. Instead of being given true parents,
infer parents for every possible joining of shuffled child messages.
Ask whether their predictions help recover an entire 128-ID sequence.
This is an offline test of composition. Exhaustive search will not scale.

## Inputs and controls

Wait for verified F373. Require Both and Child to have finished the
full schedule, at least 85% intact 64-ID messages for Both and 40%
exact touching four-piece order for Both at each resolution. If the
source fails, stop. Freeze both models. Use the 3,840 report windows
from [F386](../00386-subword-confirm/README.md), unused for the
F373 order checks. Use only the first 256 pilot windows for setup.
Select eight touching pieces of 16 IDs starting at offset 80, or eight
with gaps of 16 starting at offset 24. Use one random permutation
per story for both layouts from NumPy seed 3901. Neither original
positions nor the distances go to the predictors. Do not discard
repeats or charge alternative plausible orders as correct.

Write each fragment independently, retaining the two FP16 vectors.
Score each directed join by adding its two normalized similarities
as in [F371](../00371-subword-longpieces/README.md). Round each
edge to the nearest millionth before adding. For Both, form all 56
ordered pairs from the stored child vectors with the frozen merge at
level two. Compute all 1,680 possible links (a,b) to (c,d) involving
four different fragments. Standardize targets with F373's external
validation references. Never decode words for search.

## Compare all 40,320 permutations

* **Child** and **Low** sum the seven consecutive links from F373
  Child and Both respectively. Use Both for all remaining methods.
* **High** sums five sliding parent links. With ABCDEFGH score
  AB to CD, BC to DE, CD to EF, DE to FG and EF to GH.
* **Together** replaces each of the five interior links in Low
  with the mean of that child link and the parent link across it.
  Leave the first and last links alone. **Aligned** does this only
  on AB to CD, CD to EF and EF to GH.
* **Displaced** applies Together with the parent array from the
  previous story, wrapping around. Independent shuffles break the
  link to truth. Child scores are unchanged.

Break ties by first lexicographic permutation of the presented
pieces. Report exact recovery, fraction of seven correct directed
links, pairwise precedence, ties, rescues and losses versus Low.
Show both layouts and keep the touching test primary. Use F359's
5,000 paired bootstrap draws by story. The test concerns exact
word sequence. It cannot establish event understanding.

## Decision

Require Together to reach 5% exact touching order, gain two
percentage points over Low and beat Displaced with positive
paired lower 95% bounds for both gains. Require Together to stay
within three points of Child, including a paired lower bound
above −3 points. A point miss is negative and a bound alone
inconclusive. Aligned and the interrupted layout are diagnostic.
Keep the same rule regardless of pilot outcomes.

## Checks and cost

Bind both sources and check the five control paths plus Together
on known inputs. Require all permutations and ordered transitions
once in their catalogs. Check invariance to changing other pieces,
compose from stored FP16 children and match F373 child scores.
Use an independent permutation solver on pilot and report inputs.
Require at least 99% intact child messages in both pilot layouts.
Replay scoring from both checkpoints and recount decisions and
intervals on CPU. Stop on failed setup or unequal replay. Allow
45 minutes per stage on GPU 0 and CPU within the campaign clock.
Only open text is eligible. No fitting.
