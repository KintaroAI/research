# F311 · What do the averages hide?

**Post hoc.** The five patterns below were found while reviewing the
open archives. This is a reproducibility check on those same rows.
No model calls, fitting, new data, parameter selection or closed exam.
The earlier decisions stand. Success means reproducing the stated
counts and verifying them independently. It adds no confirmatory
evidence and makes no generalization claim.

## Five checks

1. **Phrase reuse.** Search every contiguous position in [F257](../00257-subword-corpus/README.md)
   training IDs, including crossings between records. Count an exact
   match only after comparing all IDs. For each [F259](../00259-subword-slots/README.md)
   and [F264](../00264-subword-rate/README.md) eight-ID report row,
   distinguish a window drawn at least once as a training input, one
   present elsewhere in training only, and one absent throughout.
   Use the archived starts for each schedule, and count repeated
   report rows separately. Report token and exact accuracy in each
   cell. Also check full F263, F279 and F290 rows for exact overlap.
   Familiar phrases need no document leak.
2. **Positional structure.** In [F263](../00263-subword-recursion/README.md)
   at 64 and [F279](../00279-subword-depth/README.md) Trained at 256,
   score each single-slot replacement against two splices. Join the
   corresponding halves of the donor and source IDs, then separately
   join their unaltered greedy decodes. Use the original half-panel
   shift. The swaps are equivalent under row rotation, so count only
   one. Contrast Vector with Mean in the same positional convention.
   Mean pools contextual positions under a causal mask. Its first
   slot cannot see the second half. Count archived equal-prefix,
   different-suffix witnesses for first-slot byte equality at every
   F263 depth. A missing witness leaves that check untested. The
   splice test measures decoder behavior under this donor distribution.
3. **Regressions.** Split positions by F257 training counts below
   1,000, 1,000 through 9,999, and 10,000 or more. Include every ID
   and name. For F279 on 512 × 256, compare four Copied 64-ID packets
   to four Trained ones and to the Trained root. Include [F294](../00294-subword-reopen/README.md)'s
   one extra quarter chosen by expected errors. For [F289](../00289-subword-preserve/README.md)
   compare the old read to Current and Both reading old or new writes
   on 2,048 × 64. Count newly wrong, repaired, stable right and stable
   wrong at token and whole-passage level. Fresh writes and reading
   earlier messages measure different abilities.
4. **Animal families.** Recount [F303](../00303-subword-samepacket/README.md)
   projected search by family for Both, Current, Next and Synopsis.
   Score intact, neutral and scrambled contexts on [F290](../00290-subword-neighbors/README.md).
   Count exact intact returns jointly with a correct address. Count
   cross-side occurrences of the eight literal marker IDs in [F281](../00281-subword-matched/README.md)'s
   262,144 training rows, comparing Passage with Synopsis and Next.
   Count once per row per direction, ignoring epochs. An ID can
   occur inside a longer word. Zero such co-occurrences leaves open
   prior exposure, indirect associations and other spellings.
5. **Literal coverage.** For all six [F306](../00306-subword-symbols/README.md)
   keys on intact and neutral panels compare only aligned fields in
   F290's packets. Divide the 336 directed queries into target overlap,
   distractor-only overlap and no overlap. Report Count credit, cosine
   credit and the result from unequal fields alone by family. For
   literal Count with equal tie splitting the upper bound given these
   groups is one, zero and one quarter respectively. This bound applies
   only to Count. Compare the full cosine vote vectors with those from
   unequal fields alone. Keep both directions in one gallery together
   when interpreting the results. Each family has 84 directed queries.

## Known results to reproduce

All counts are exact, with split ties compared to 1e−9. Gallery
order is cat, dog, rabbit, horse against kitten, puppy, bunny, pony.

* Of 16,384 windows, 7,637 occur in F257. F259 drew 2,626, F264
  drew 3,750. Mean recovered 8,477 of the 8,747 absent windows
  exactly. G1, G2 and G4 recovered 4, 260 and 4,484. G4 got
  63,286 of 69,976 absent IDs. G1 drew 1,049 of its 1,084 exact
  successes. There were zero complete matches for 2,048 F263,
  512 F279 and 336 F290 windows.
* Of 131,072 positions, F263 Mean matched 128,819 spliced original
  IDs and 130,842 spliced decodes. Vector matched 23,855 and 24,097.
  F279 Trained matched 93,287 and 126,588.
* Of 3,896 middle-band positions, F279 went from 3,141 to 2,621
  at 64, losing 618 and repairing 98. The upper band gained 509
  net. The root got 56 middle-band IDs and F294 got 869. On old
  F289 messages Both lost 92 of 1,023 perfect passages and recovered
  241 previously imperfect ones.
* Both received 42, 28, 44 and 53 intact votes, 16, 25, 26 and
  29 neutral votes, and 35, 29, 43 and 51 scrambled votes.
  Synopsis had 14, 98, 41 and zero paired marker occurrences.
* F306 Synopsis 48 B intact had 12, 21 and 303 queries in the
  three coverage groups with Count credit 12, zero and 75.75.
  Removing equal-field terms changed zero cosine votes.

## Qualification and verification

Use only pinned, verified CPU inputs. Check score and setup links,
file digests, ID order, original decisions, real galleries and each
frequency band. Test exact search on planted repeats, offset boundaries
and false candidates, shuffled halves, losses versus repairs and ties
with fields deliberately permuted. Use whole archived arrays for the
recount. Save row masks, regenerate them and repeat all measurements.
Independently audit with a different exact search, direct counting of
transitions, splices and candidate rankings. Stop as inconclusive on
failed controls, changed inputs, nonfinite data, inconsistent audit or
a command over 20 minutes. A consistent mismatch with the listed
counts is a failed reproduction. All other splits are descriptive.
