# F503 · What part of the 16K deficit can position changes remove?

Preliminary [F492](../00492-recsa-tail/README.md) showed DenseLong
rising from 2.14 to 5.20 bits per subword with 16K history. Absolute
shifts at fixed length barely moved the mean. A common offset
cancels in exact rotary dot products. The longer history also adds
distractors, increases the number of softmax competitors and creates
**relative** distances unseen during training. Check sensitivity
to longer distances before interpreting any advantage over Dense.

## Change only the angles

Freeze F435 DenseLong. Use F492's 28 16K input windows with 512
scored next IDs each, and F435's intact and interrupted 128 pairs
at 16K. Reproduce the original DenseLong loss, choices, placements
and scores. The reset comparison for ordinary words is the same
DenseLong at 4K on exactly the same 14,336 targets. For names
compare to F435 Lead4K and the matching F480 local, chronological
and mixed 16K controls. Use the existing BF16 path.

Change the 32 frequency pairs of all heads in all layers.
Pair j is numbered from 0, fastest, to 31, slowest. The reference
frequency is 10000 to the power −j/32. Use the ratio r between
input length and 4,096, here exactly four. Keep the attention
temperature and all projections fixed. These are simple controls
for this reader. No tuning, training or claims of a full reproduction
of another positional method.

* Original keeps all frequencies.
* Uniform divides every frequency by r.
* Graded divides each frequency by r to the power j/31.
* Bands leaves j through 15 unchanged, divides j from 24
  onward by r, and interpolates the exponent from zero at 15
  to one at 24. This is the primary comparison. It keeps the
  fastest half unchanged to preserve fine distinctions.

## Decision and limits

At 16K require recovery of at least 90% of the unscaled Dense
loss increase against the reset. Require the lower paired bound
of the margin (saving minus 90% of the original increase) above
zero. Require at least 90% of the 4K intact pair count, and at
least ten more intact pairs than Original with positive lower
paired bound. Also report overlap with 4K wins, whole vocabulary
first choices when recorded and directional margins. A practical
quality test additionally requires an upper cost bound below .03
bits over reset at 16K. Apply all thresholds to each variant
independently. Treat point misses as negative, uncertainty alone
as inconclusive. Use 5,000 paired percentile resamples with seed
5031 and whole stories or 16K windows as units.

None of the intact questions forces distant use. Report interrupted
preferences separately, and check Local's inability to see the cue
in every interrupted pair. This probe asks whether the reader can
protect a nearby skill inside a long input. All arms pay the full
quadratic cost. A better dense baseline would narrow the quality
advantage attributable to the search structure. A miss would
leave other positional methods open.

## Checks

Verify F435, F480, F492 and upstream inputs. Require the same
4K positional table at r=1 in every arm, explicit frequency tests
and valid target alignment. Require exact original 16K costs
and both placements before testing changed positions. Check future
isolation, finite forecasts, coverage and scoring. Recompute the
comparison in a new process. Audit the saved rotary parameters,
paired answers, statistics and thresholds on CPU. Open data only.
