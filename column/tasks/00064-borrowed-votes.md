# 00064 · Does the returning pair need its own votes?

**28 December 2026** · [C73](../00073-borrowed-votes/README.md) · [C71](../00071-pair-recall/README.md)

C71 reinstated a saved pair after four successful checks. It solved
returns faster with the saved ballot than with the same addresses and
empty votes. All pairs used XOR. Could any trusted rule have supplied
that head start? Does acting on the check result help relative to
reopening the old pair every time?

## Controlled rule assignment

Use C71's full Return, Novel and Stay streams and timing. Reuse
6501, 6502, 6601, 6602, 6801, 6802, 6901, 6902, 7101 and 7102.
Report two fresh layouts 7301 and 7302 as a separate group. Keep
C71's two checks, 24 independent fair inputs and eight receivers.
Assign the eight possible triples of XOR and its complement XNOR
to the eight receivers once each, shuffling with an independent
random stream per layout. A, B and C thus have independently
balanced signs within each layout. A receiver keeps its assigned
sign for each pair across training and open probes. No rule label,
true pair identity, sign, change cue or probe outcome reaches the learner.

A uses adjacent original positions j and j+1, B shifts forward one
at scene 385. At 1,025 Return uses A again, Novel uses the next
pair C and Stay continues B. C and A each share one input with B
and none with each other. Each task runs through 1,536 with the
same 256-scene fair probes. Reproduce C71's all-XOR receiver trace
and scores in every earlier layout and condition.

## Interventions

Follow C71's local alarms, sender count resets, ranking, re-entry
timing and competition. The first mistake by a leader with full
pattern coverage, at least 32 checks and a consistent two-input rule
saves its pre-error record. A different trusted pair's first error
raises alarm two. Test the saved pair on the next four scenes in
place of ordinary challengers while the active leader predicts.
Never train on those four frozen checks. Require four matches for
acceptance. Keep identical probes, second alarm and re-entry timing
across all reinstatement methods. Never force the live prediction.

- **Recall** reinstates the saved pair and its ballot on acceptance.
- **Borrow** makes the identical decision using A's frozen votes.
  On re-entry alone replace their signs with the signs of the second
  trusted leader immediately before its error. Swap the two counts
  within a pattern when signs differ. Preserve each pattern's
  observation total and absolute margin, age, priority and reserve.
- **Addresses** uses the same accepted inputs with empty votes.
- **Blind** performs the same four checks, reinstating A's inputs
  and ballot after the fourth regardless of the check result.
- **Probe** does all four checks and ignores the outcome.
- **Reset** keeps ordinary challengers without stored votes, as in
  C71. It prices the opportunity cost of checking the parent.

## Decisions

Primary outcome is pre-feedback errors on the first 32 scenes after
the branch, including receivers without both alarms. Also score 8,
128 and all 512, strict common votes, paired corrections and losses,
fallback effects, frozen errors after 8, 32 and 512, exact rule
use and stable recovery. Split A and B by matching and conflicting
signs, then by acceptance as a diagnostic. Track actual wrong
parent use, false recalls on Novel, missed alarms, checks displaced,
storage and CPU.

1. For specific memory require Recall and Borrow identical on
   matching signs. On conflicting returns require at least one
   activation and fewer first-32 errors with Recall than Borrow
   and Addresses in each group, with no more final test errors.
   Report if the specific advantage is transient.
2. Require Recall over Reset and Probe on both first-32 and
   full live Return errors in each group, no fewer exact final
   Return leaders, no change on Stay and fewer live errors across
   equally weighted Return and Novel in each group. Report false
   acceptances relative to C71's one-in-eight limit.
3. To credit using the four-check verdict itself require identical
   return histories to Blind, fewer total Novel live errors in
   both groups and no worse final Novel test errors. A tie or
   mixed result leaves this value unresolved even if recall helps.
4. Stop on archive drift, failure of independent reconstruction
   or a failed repeat. CPU and open probes only. No extra seeds
   or retuning. Repeat evidence, summary and viewer byte for byte.
