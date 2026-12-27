# 00080 · Can smaller surprises add up to an early warning?

**2026-12-27** · [F00093](../00093-accumulated-error/README.md)

The personal reference in [F00090](../00090-personal-alarm/README.md)
missed both i↔o conflicts. Consecutive crossings discard the evidence
when one reading falls just short. Test a one-sided cumulative sum.
Use the same fixed traces, with no retraining or forecast changes.
The failures informed the hypothesis.

## Change only how evidence is accumulated

Use the same 128 previous wins by the winning learner, excluding the
latest four excerpts as in F00090. Until 128 such wins are available,
use the pooled reference of 128 preceding winning errors with the
same gap. Warm up on the first 131 excerpts. Keep all history across
every transition. At each step score only the newest excerpt once.

- Standardize its winning loss by the reference mean and population
  standard deviation, flooring the deviation at 0.1/3 as in F00090.
  Clip the result to the interval from −4 to 4.
- Start a single counter at zero. Add this score minus 0.5, then
  floor the counter at zero. Raise the first alarm at 16 or more.
  This takes at least five readings even at the clip limit. Sixteen
  consecutive readings averaging 1.5 suffice. Keep recording after
  the first alarm. No tuning on the traces.

## Stop and compare

Require silence on all paired histories, ordinary stories and
same-source controls required by F00090. Require the two a↔e
controls in both orders to trigger by 16. Stop consideration for
active branching at the first control failure. Always finish scoring
the archived traces for diagnosis. Compare to F00090 at the same
0.03 and 0.15 limits on the six other exchanges in both orders.
Require both i↔o cases by 16 with all controls correct for progress.
Require every harmful case by 16 and all other stress cases silent
for a reliable detector at each limit. Report misses, false alarms
and control damage even on failure. Keep the first alarm latched.

Check the incoming archive, histories, clocks, references, decisions
and exact rerun. Test a separate calculation of the counter and
first alarms. Keep the closed exam sealed. No model or corpus access.
