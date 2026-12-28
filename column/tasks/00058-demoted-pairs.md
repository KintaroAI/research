# 00058 · Should the challenger schedule change when every pair is demoted?

**28 December 2026** · [C67](../00067-demoted-pairs/README.md) · [C64](../00064-waiting-pairs/README.md)

C64's Wait saved 427 live errors after noisy practice and had three
seed reversals. It rechecked displaced leaders promptly but produced
38 exits against Count's 21. [C63](../00063-noisy-practice/README.md)
showed that even a correct AND could spend much of recovery demoted.
Use the local demotion state to choose when to spend the challenger turn
on the longest wait. The trigger may be common enough to duplicate Wait.

## One change

After wiring at 128, **Local** chooses Wait only when all remaining
pairs are demoted before the prediction. Otherwise choose Count. An
undemoted pair always outranks a demoted one, so the leader's existing
flag tells each receiver which case it is in. Ignore vote ties, hidden
roles, true answers, boundary times and observed outcomes of alternative
schedules. The current answer cannot be used to choose its own challenger.

Count chooses the nonleader with the fewest lifetime checks. Wait chooses
the one that has waited longest since a check. Keep lifetime counts and
refresh timestamps of both selected pairs on every step after wiring,
including under Count within Local. Start all clocks together at 128
and use C64's ID ties and reserve rule. Keep both exactly two checks
and full prediction coverage at each step after wiring. Count storage,
clock writes and training CPU.

Reuse C64's checksum-pinned Count and Wait evidence on its ten seeds.
Run Local from scratch on the same examples. On **6701–6704** run all
three from scratch with C64's code. Match inputs, discovery, wiring,
schedule of report flips, clean targets, votes before wiring and probes.
Use all visible and hidden cases, clean or six corrupt reports, Short
and Long. Each even-indexed input and its copy share observation errors
of probability 25% through 128 or 384 respectively. Copies separate
at 385. Learners see observed bits and only their own correctness bit
after each prediction. Preserve Adjusted, Raw, Fixed, Shuffled, Open
and Wide. Wide checks 28 pairs instead of ranking only through 128.

## Decision and stop

Long Adjusted, visible inputs, is primary. Use C64's adoption test
separately against **each** fixed schedule on the original and fresh
cohorts. Require fewer pooled mistakes over live recovery (385–640),
common strict votes in live recovery, lifetime (1–640) and final frozen
independent fair probes. Require no live reversal by seed after combining
report conditions. Ties fail a pooled gain. Recommend a change only
if all four comparisons pass. Separately test whether Local preserves
the number of accessible pairs ending on the exact original AND under
Wait while producing fewer exits, in both cohorts. If trigger and fixed
schedule never differ on a cohort, there is no effective comparison there.

Measure use and duration of the trigger in practice (129–384) and
recovery (385–640), including entries, exits, continuous runs cut off
by the end, and whether Wait and Count would choose a different challenger
from the same local state. That last measure is a post-run diagnostic.
Count changed histories, matched-list gains and regressions, C64 exits
from a correct original AND, rechecks, returns and stable endpoints.
Distinguish C64's three live reversals from the four new draws. Report
Short separately, plus hidden results, demotions, hypothetical majority
substitution and the C63 ranking controls. Score every answer. Retain
frozen interventions after 384 and 640 with no updates.

Stop for any drift in archived controls, matched streams, discovery,
coverage, budgets or scoring. Rebuild from raw evidence and reproduce in
a fresh directory. CPU only. Keep the closed exam sealed. This closes the
schedule comparison, with no threshold search, new schedules or extensions.
