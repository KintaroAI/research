# Task 00007 · Does the pair add anything beyond background activity?

**Date** 2026-12-27

**Status** Complete. See the [results](../00033-discount-activity/README.md).

**Experiment** [ts-00033](../00033-discount-activity/README.md)

## Question

In [ts-00032](../00032-refuse-links/README.md) a shared rhythm made all 64 false pairs
look useful. A receiver can observe whether many other senders are active. Does requiring
the pair to beat a prediction from those senders help it refuse the false links?

## One additional check

Repeat the six training conditions of ts-00032 on seeds 31001 and 31002. Keep the same
512 fitting observations, 128 validation observations, centered change ranking, eight
candidates, 28 pair trials, selected pair, four-entry table and constant guess. Test
sparse AND and changing XOR with slow decoys, plus the strong shared rhythm in AND.
In each case compare visible parents to a hidden second ring with the same input rates.

The old gate keeps a pair that beats the constant by at least four net correct predictions
on the 128 validation observations. Keep that requirement and add just one more.

- On each fitting or validation row exclude **both proposed senders**. Count how many of
  the other 62 observed senders are on. Call it high activity if strictly more than half
  are on. A tie is low. Only sender bits contribute, with no receiver outputs, hidden bits,
  locations, phase labels or rule IDs entering the count.
- Learn the receiver's majority output separately for low and high activity on the 512
  fitting observations. Use its original constant guess for empty bins and ties. Freeze
  this two-entry table before counting validation wins.
- Keep a pair only if it **also** beats this activity prediction by at least four net
  correct predictions on the very same 128 rows. Never promote another pair. Every
  refusal still outputs the receiver's original constant. No background signal is
  needed at deployment.

Activity is global during learning. A shared count of the observed population and
subtraction of the two proposed bits suffices. This design assumes many senders reveal
the common cause. It could miss local causes or suppress useful redundant links. It
requires no information about which groups of senders belong together.

## Predeclared decision

Freeze both versions for both seeds before drawing any of the 1,024 new fair test rows
per seed. Share those fresh rows across gates and tasks. No tuning, test-based selection
or new trials. Check that the first gate reproduces the previous training decisions and
that every connection kept by the second was kept by the first. Stop on a mismatch.

Use the same criteria as ts-00032 for each seed and task separately.

- With visible parents retain at least 28 of 32 exact pairs. Score at least 95% of test
  bits in AND and 90% in XOR, within four percentage points of forcing the same pairs.
- With hidden parents refuse at least 28 of 32 pairs and stay within two percentage points
  of the constant's test accuracy. In the shared rhythm case, additionally remove at
  least 24 false pairs and improve all-receiver test accuracy by at least eight percentage
  points over the previous gate.

Pass only if all those checks hold on both seeds. Report acceptance, prediction accuracy
with fallbacks, accepted-only accuracy where defined, false refusals, validation gains
and the cost of the global signal. A pass only covers these synthetic schedules.
