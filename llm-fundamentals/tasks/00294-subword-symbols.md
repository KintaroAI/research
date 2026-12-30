# F306 · Is there a shared symbol for an animal?

[F290](../00290-subword-neighbors/README.md) found related words
using the 48-byte Synopsis key. Did different stories actually use
the same symbols, or did **different** symbols point in similar
directions? This is a secondary analysis on open results. No fit,
fresh text, model calls, new labels, tuning or closed exam.

## Split the original similarity into two exact pieces

Use all six [F286](../00286-subword-keyrate/README.md) fitted
dictionaries on F290's saved hard messages, two models times
three budgets. Each packet has 2, 8 or 32 twelve-bit fields. Each
field has its own dictionary. An ID in one field need have no
relation to that ID in another. The first 336 messages are intact
16-subword windows in 42 galleries, with cat, dog, rabbit and
horse on one side and kitten, puppy, bunny and pony on the other.
Use both directions. Use the next 336 messages for the neutral
“pet” substitution. Leave the two earlier studies unchanged.

* **Cosine**. Normalize the concatenation of the selected
  dictionary rows and sum the dot products of corresponding fields.
* **Same**. Keep only terms where the two IDs are equal in that
  field. Preserve the original denominator.
* **Different**. Keep only terms where they differ. The two
  contributions must sum to the original cosine. Neither ranking
  has to resemble the original ordering.
* **Count**. Compare by number of equal fields, ignoring all
  dictionary values. A consistent relabeling in a field must leave
  every choice unchanged. Count how often the correct pair shares
  at least one field, how often any candidate does, and how many
  ties and perfect wire collisions occur.
* **Scrambled**. Reassign all 4,096 dictionary vectors at random
  within each field, using the same permutation on both sides.
  This preserves exact symbol matches while intervening on geometry
  and row lengths. Use 64 draws from seed 3061 restarted for each
  arm. Report the mean of the cosine votes and their range.
  Treat those draws as interventions on the same cases.

Report equal-field counts for related and unrelated pairs. Score
intact and neutral panels with independent four-way choices.
Split all ties within 1e−9 of the best score. Resample whole
galleries 5,000 times stratified by orientation with F290's seed.
Report both directions, four families, 95% intervals and paired
differences. Do not treat either the eight queries per gallery or
the permutations as independent stories.

## Primary and controls

**Synopsis 48 bytes** is primary because it passed F290's discrete
screen. Ask if exact symbol identity by itself recovers the family.
Require Count at least 40%, a lower bound above 25%, both directions
above 25%, a positive paired lower bound over neutral Count, and
a paired lower bound above −5 points versus Cosine. Repeat for
the five other arms as diagnostics. A different question is whether
the Different contribution alone preserves the result. Apply the
same checks. Report the paired effect of scrambling with a positive
lower bound required to call a drop. This is exploratory evidence
on four familiar word pairs, without a multiple-testing adjustment.

Require F290's setup and verified packet hashes and F286's dictionary
hashes. Reproduce its original physical scores, neutral and intact,
and decisions within floating-point tolerance. Check little-endian
unpacking against independent bit arithmetic, row norms, equality
under relabeling, swapped labels, planted shared symbols, distinct
symbols with identical geometry and tied rankings. Record the
actual contributions and votes. Require replay and an independent
CPU recount of wire identities, rankings, resamples and conclusions.
Stop on changed data, any failed control, nonfinite scores, mismatched
replay or commands longer than ten minutes.
