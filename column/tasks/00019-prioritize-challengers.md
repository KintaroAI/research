# 00019 · Should good predictions earn a challenger more turns?

**Date** 2026-12-27

[Column 27](../00027-local-agreement/README.md) missed both clean
deadlines after a perfect shortcut. On seed 1 the correct cue already
had the right tables. Two other cues briefly won before the right cue
led at +102. Test whether tracking actual mistakes helps decide which
competitor to hear from next, without losing the opportunity to discover
neglected cues.

## One change to the challenger schedule

Compare the rotating **Agreement** learner of Column 27 with **Priority**.
Both keep the same local tables, agreement scores, leader, duel rules,
retirement and budget. The new policy can change only the challenger.
It uses two error estimates for each of the 15 cues, one per direction.
Each starts at 1/2. Whenever a cue makes a prediction, update only the
direction it used, including a direction that used its fallback vote.

    new error = (7 × old error + reported mistake) / 8

Both predictions precede learning. The one bit of feedback tells whether
the deployed binary prediction was correct. This gives the reported
target and hence whether the challenger also made a mistake. Keep each
inactive estimate unchanged. The cue score is the mean of its two
directional estimates. Equal weights use the known symmetry of the two
marker orders. Use exact rational comparisons. The estimate measures
the cue across its changing spatial choices. Never reset it when the
leading pair or the incumbent changes.

Use normal rotation on odd-numbered scenes, starting with scene 1.
On even scenes compare the incumbent to the other cues tied at the top
structural rank **before** seeing the new scene. If the best such rival
has an estimated error at least 1/16 below the incumbent's, call it.
Break equal losses in reverse lexical order. Call this a priority turn
even if rotation would have chosen that rival. A priority turn leaves
the ordinary rotation cursor unchanged. If none qualifies, rotate
normally through viable cues. Do not query a second cue when none
survives. This lightweight schedule limits extra trials of any favored
rival and gives broad discovery at least half of the opportunities
while rivals remain. A rarely tested but lucky rival might still waste
trials. The error estimates alone cannot promote one.

Cues rank by viable directions and then complete directions. A tied
challenger can take over by winning two disagreements within 64 scenes.
Keep the exact [Column 26](../dev/short_duels.py) eligibility, rank
override and reset logic. Each observed direction can query its leading
pair and up to three least-observed alternatives. At most two cues,
eight actual two-bit pair messages from 225 possible cue and input
pair combinations, and one external correctness bit per scene.
Retain Column 27's equal-patch agreement priority, majority predictions
and retirement with at least `3 + floor(n / 32)` contradictions for
every two-input rule. The tolerance was chosen with 1% corruption in
mind. No replay, task identity, validation labels or phase information.
Count local score computations separately from communication.

## Streams and measurements

Use the same 1,792 scenes, seeds 0 and 1, clean feedback or the same 18
flips from `Random(25000 + seed).sample(range(1, 1793), 18)` as Column 27.
Six markers appear in varying order with gaps. Six visible bits are
independent and fair. A before B calls for AND of cells 1 and 2. B before
A calls for NAND of cells 3 and 4. Repeat with cell 2 replaced in the
target by a fresh hidden bit. E/F agrees with A/B with probability 7/8
on the original stream or perfectly on the shortcut stream through scene
1,280. The final 512 marker orders are uniform. Reproduce prior Agreement
traces and decisions for every admitted known case.

Record true mistakes before each update. Keep all seven clean exhaustive
checks at 128, 512, 1,280, 1,288, 1,312, 1,408 and 1,792 updates. Each
covers all 720 orders with longer gaps, all 64 visible rows and both
hidden values if applicable. Track the shift leader, the first prediction
by A/B in either seat and as leader after the shift, and when A/B with
the right complete visible tables stays selected, leaving any hidden
direction empty. Also report when A/B becomes the only viable cue. Track
priority turns, selections of A/B, false promotions, errors over all
1,792 and the last 512 scenes, costs and hidden regressions. Record
pre-choice estimates to help explain any starvation or lucky early wins.

## Gates and stopping

For each comparison, require Priority to finish with only the A/B cue
viable, exactly one correct surviving pair and 100% clean test accuracy
per visible direction, and zero surviving pairs with 75% accuracy for an
A-first hidden direction. Require the same budget and at most 53 extra
true errors per run against Agreement.

1. **Original.** Run both methods with seeds 0 and 1 crossed with visibility
   and 0 or 18 feedback flips. Require all eight comparisons to pass.
2. **Perfect shortcut.** Only after the first gate passes, repeat all eight
   comparisons with the perfect shortcut. Add three requirements. The
   first stable update must fall within 64 updates after the shift with
   clean feedback and within 128 with 18 flips, in every case. Mean true
   errors over the last 512 scenes must fall strictly at each dose across
   its four cases. In clean visible cases when both methods start the
   shift on E/F, require strictly earlier stable selection for each such
   case. Report unmatched starts separately. None can demonstrate faster
   recovery from the same incumbent.
3. **Blind confirmation.** Only after both gates pass, run seeds 2 and 3
   on both streams with both methods, both visibility conditions and both
   doses. Apply the same original and shortcut criteria separately on
   these seeds. Keep their results separate. Do not inspect these streams
   before admission.

Count recovery delay from 1,280 with a minimum of zero. Failure to stabilize
misses the deadline. Stop before any stage whose prerequisite fails.
No tuning, reseeding or additional conditions. Keep negative results.
Use CPU only. Repeat, independently reconstruct the active choices and
scores, verify checksums and provide a self-contained interactive viewer.
