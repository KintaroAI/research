# 00096 · When does silence teach a lower rule?

**28 December 2026** · [C105](../00105-visible-changes/README.md) · [C90](../00090-hidden-logic/README.md) · [C101](../00101-unique-rule/README.md) · [C103](../00103-wait-for-evidence/README.md)

On the one-bit walks of C90, C101 and C103 an upper XOR
revealed every change of either sender. A gate like AND can
hide a change. Test whether remembering when a reader proved
sensitive to a sender lets us safely teach from later silence.
Supply the correct pairs and reader routes to isolate teaching.
Discovery of those routes is outside this test.

## Task and information

- Reuse C101's 24 new walks, seeds 10101–10124, their lower
  rules and reader addresses from the pinned archive. Add 24
  fresh C90 draws, seeds 10501–10524. Draw eight distinct raw
  positions among 24. Neighboring pairs on that ring detect a
  random two-bit pattern up to sign. Each reader takes the
  pair at its shuffled address and the pair two places later.
- Replace every upper XOR with a hidden indicator of one
  two-bit message pattern up to sign. Assign all eight such
  tables once per layout using a permutation of 0 through 7
  from Python Random seeded with visible- followed by the
  layout number. Codes follow C90. Every practice stream has
  a random first scene and 1,023 uniform single-bit flips.
- Supply raw pair addresses and subscriptions only. No hidden
  rules or signs, lower labels, flip indices or old weights.
  Each reader guesses before getting one correctness bit.
  Recover the answer from that bit and the guess. Before a
  reader can practice it guesses zero. Learners make one pass.

## Matched teaching through scene 512

Teach each sender from its first subscriber in reader order,
as in C101. Observe the initial pair pattern. At each following
scene a sender detects whether its own input pattern changed.
Only then request a packet from that reader, containing the
answer-change bit and the two raw bits of its *other* pair.
They stayed fixed during this transition. Keep traffic and
timing identical across all two-layer methods.

If the reader changed, its output distinguishes the sender's
two states in this other pattern. Call it a witness. Each
sender remembers the witnessed patterns in four bits. A change
is always taught. Choose which **silences**, unchanged answers
on transitions of the sender's own pair, to teach as no change.

- **Visible** accepts a silence only under a witnessed pattern.
- **All** accepts every silence as in C90. **Flips** accepts
  none. **Known** also accepts none and has the extra valid
  prior that XOR cannot be a lower rule. This matters because
  XOR can fit every positive lesson on a one-bit walk.
- **Offset** reads the same witness list at the current pattern
  XOR 01, 10 or 11, one separate fit per offset. This keeps
  the same checks and changes and breaks the context match.
- **Draw** gives each sender exactly Visible's number of silent
  lessons and the same positive lessons. After the first change
  in the reader triggered by that sender, count silent transitions
  by the four undirected edges of the sender's two-bit square.
  Count how many Visible would take. At 512 sample that many
  edges uniformly without replacement from the counts. Only
  counts survive, with no stored scenes or extra feedback.
  Use three independent Python Random streams per sender with
  string seeds draw-LAYOUT-SENDER-DRAW, draws 1–3. This tests
  whether the volume of teaching suffices.

Use C86's five genuine rules modulo complement (four for Known).
Count disagreements only on accepted lessons, choose the minimum
in C86 order and make the initial pattern output zero. Report
ties, zero-error viability, unique evidence and actual correctness
up to sign separately. Apply Draw to each prefix using fresh
copies of its stream. Intermediate scores never affect training.

## Output practice and controls

From 513 through 1,024 use each frozen sender once per scene.
Each reader votes for the recovered answer at one of four
message combinations. **Direct** votes on the raw quartet
from scene one and **Late** starts that same 16-entry table at
513. All ties and missing entries predict zero. No privileged
data controls voting. Charge each method for training, messages,
active tables, stored counts, calls and raw reads.

## Decisions

- At 64, 128, 256, 384 and 512 count correctly selected sender
  rules up to sign. At 512 use the evaluator to check whether
  accepted silence was valid. Split senders by how many partner
  patterns could enable them (one or three). Compare the rules
  still compatible with all observed teacher input and output
  combinations and some free upper table. Use only the first
  512 scenes for this diagnostic. Independently count possible
  partitions on the complete 16-assignment functions.
- At 640, 768, 896 and 1,024 score all 16 assignments of each
  quartet, complete coverage, live mistakes, and errors on 512
  fresh recipients per layout. A solved reader must have visited
  all entries and be right everywhere. At 1,024 also test full
  message substitution from 512 disjoint donors and individual
  sender flips. Compare the latter with the true gate's response
  to that intervention. Count excess and missed changes.
- **Primary.** Credit Visible over each of All, Flips, Offset
  and Draw separately only for strictly more correct senders
  at 512, more solved readers and fewer test errors at 1,024
  in each cohort. Use the mean of the three related fits for
  each control family. Check omission of each single layout.
  A complete teaching advantage requires all four comparisons
  and no false lessons. Ties leave that comparison inconclusive.
  Test Known separately under the same criterion. For Direct
  and Late compare solved readers and errors at 1,024 in each
  cohort, keeping live mistakes separate.

Stop for invalid timing, leakage, unmatched packets, nonmatching
Draw quotas, failed independent reconstruction or a repeat that
differs in scores, histories or viewer. Keep negatives. No added
groups or tuning. CPU only. Leave the closed exam sealed.
