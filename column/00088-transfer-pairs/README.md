# c/00088 · Which equally accurate grouping transfers?

**Complete · 2026-12-28** · Source `c/00088` (`b048ba1f`) · [Plan](../tasks/00079-transfer-pairs.md) · [Runner](../dev/transfer_pairs.py) · [Reproduce](Makefile)

**The next task determines which grouping helps.** Two frozen
solutions to [C86](../00086-shared-pairs/README.md) tied at
**24.12%** error on unseen inputs after eight new reports.
When just one grouping could express the new rule, it missed
2.33% and the other missed 35.02%.

Learning both readouts and choosing the one with fewer conflicts
cut error to **17.76%**. A direct table missed 26.92%. The choice
helped overall on every layout, at twice the training lookups of
one fixed route. When neither route could express the task,
**every strict preference hurt** across 831,040 choices.

[Replay a choice](/home/user/data/research/column/exp_00088/001_transfer_pairs/comparison.html) · [Scores](/home/user/data/research/column/exp_00088/001_transfer_pairs/summary.json) · [Evidence](/home/user/data/research/column/exp_00088/001_transfer_pairs/evidence.json)

## Same four inputs, new combinations

C86 learned four-bit parity from one-bit changes. **Demand**
paired the four relevant positions using request counts.
**Shuffled** permuted the replies before choosing pairs.
Both solved every old task. Their pairings differed on 35 of
48 readers, including four of eight on layout 8602, where both
networks used the minimum eight senders.

Keep each reader's four raw inputs. Divide them into two
pairs in all three ways. Take the XOR of each pair, then
apply any genuine nonlinear two-input Boolean rule. There are
eight, with one rare entry in the four-entry table, either
zero or one. Every reader gets all 24 tasks. No preference
is given to C86's hidden grouping. We checked which frozen
message pairs could represent each task on all 16 raw patterns.

Start a fresh readout on every subset of four, eight or twelve
distinct patterns. Show each row once in increasing binary
order. Give each method one correctness bit after it predicts.
It recovers the answer from its own guess. Freeze after the
last report and test on the complement. Each readout predicts
its majority for that entry. Missing and tied entries use the
majority across all reports so far and then zero on a tie.

- **Demand** and **Shuffled** train four entries indexed by
  their two frozen sender outputs with their original signs.
- **Select** trains both using the same recovered answer.
  Count conflicts by summing the smaller vote count at each
  entry. Take the route with fewer conflicts, keeping Demand
  on ties. Choose before each guess and once after training.
  [C78](../00078-first-disagreement/README.md) chose between
  trained readers. Here both candidates start empty.
- **Direct** learns 16 entries on the raw inputs. **Parity**
  learns two entries from Demand's frozen old answer alone.

The task start, reader identity and old input support were
supplied. No learner received the new pairing, rule, route
score or held answers. Each old network stayed frozen. The
old outputs of Demand, Shuffled and Direct were unchanged and
correct on 768/768 patterns each before and after transfer.
This checks retention with explicit access to the old task.

## After eight reports

Each of the 1,152 tasks has 12,870 possible practice subsets.
These are repeated uses of 24 functions across frozen starts.
The errors below cover every remaining row on every subset.
The final row weights tasks equally.

| Which grouping fits | Tasks | Demand | Shuffled | Select | Direct | Parity |
|---|---:|---:|---:|---:|---:|---:|
| Demand only | 280 | 2.33% | 35.02% | 2.33% | 26.92% | 32.08% |
| Shuffled only | 280 | 35.02% | 2.33% | 7.27% | 26.92% | 32.08% |
| Both | 104 | 2.33% | 2.33% | 2.33% | 26.92% | 32.08% |
| Neither, same routes | 208 | 35.02% | 35.02% | 35.02% | 26.92% | 32.08% |
| Neither, different routes | 280 | 35.02% | 35.02% | 36.59% | 26.92% | 32.08% |
| All | 1,152 | 24.12% | 24.12% | 17.76% | 26.92% | 32.08% |

Each fixed route passed its own transfer test. Neither had a
general advantage. Select made **21,065,216** errors in
118,609,920 held answers versus **28,609,536** for either
fixed route. It beat both on all six layouts and also beat
Direct and Parity overall. On 8602 it missed 19.76%. Layout
errors ranged from 15.40% with eight distinct choices on
8401 to 20.85% with three on 8403.

| Method | Live errors | Rare held errors | Common held errors | Perfect on all 16 |
|---|---:|---:|---:|---:|
| Demand | 32.65% | 61.03% | 11.82% | 31.78% |
| Shuffled | 32.67% | 61.03% | 11.82% | 31.78% |
| Select | 30.70% | 43.07% | 9.32% | 52.56% |
| Direct | 35.96% | 100.00% | 2.56% | 1.92% |
| Parity | 35.18% | 77.44% | 16.96% | 0.00% |

The rare outcome accounts for one quarter of held answers.
If any rare row remained unseen, Direct had shown at most
three rare rows out of eight. Its majority fallback then missed
every withheld rare row. Perfect counts subsets where every
output was right, including practice. Live errors depend on
the presentation order. Final forecasts depend only on counts.

## Force the opposite choice

Keep both trained readouts unchanged. For each held answer
force the opposite route. Both branches reproduced their
standalone forecasts. Strict choices followed different
conflict counts. Ties favored Demand even on the 504,280
ties where only Shuffled could represent the new rule.
This accounts for the asymmetry in Select's errors.

| Decision after eight reports | Subsets | Chosen errors | Opposite errors | Improved subsets | Worsened subsets |
|---|---:|---:|---:|---:|---:|
| Strict, one fits | 6,198,640 | 154,560 | 16,152,640 | 6,175,680 | 22,400 |
| Strict, neither fits | 831,040 | 2,822,400 | 1,912,960 | 0 | 831,040 |
| Tie | 7,796,560 | 18,088,256 | 18,088,256 | 367,920 | 367,920 |

Strict decisions changed 17,902,080 held forecasts and saved
15,088,640 errors against their reversals. Ties changed
5,331,200 with no net saving. The better conflict score
sometimes selected a route still missing a needed entry.
A preference alone could not establish whether the route
could express the target.

**Why every strict choice failed when neither fit.** In
the viewer choose **8602, R1, eight reports, pairs 2 + 10
and 16 + 18, rule 0001, Shuffled selected**. Shuffled fits
practice with one error against Demand's two. Held errors
are three against two.

For each incompatible pairing, two of its four message
entries each contain two rare and two common rows. Any
fixed prediction at either mixed entry misses two rows.
The other two entries have only common outcomes. With eight
reports, a strict preference requires at least one rare row
to remain unseen. If all four rare rows were shown, each
mixed entry would already contain its two rare rows. Both
routes would count the same conflicts, one for each shown
common row of that same four-bit parity.

So on a strict choice the observed majority is common. Even
an unseen pure entry gets its correct common answer. Both
routes therefore miss exactly four of the 16 rows. Every
error saved in practice costs one on the remaining rows.
A [post-hoc check](/home/user/data/research/column/exp_00088/detail.log)
verified this identity on every strict failure. In **454,720**
of them the preferred route had **zero** practice conflicts.

## More reports and costs

| Reports | Subsets per task | Demand | Shuffled | Select | Direct | Parity |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 1,820 | 28.33% | 28.33% | 26.64% | 34.51% | 30.33% |
| 8 | 12,870 | 24.12% | 24.12% | 17.76% | 26.92% | 32.08% |
| 12 | 1,820 | 27.60% | 27.60% | 18.57% | 25.00% | 37.14% |

With twelve reports, matched fixed routes missed only 0.05%
of unseen answers. Incompatible ones missed 41.37%. More
reports can make the remaining predictions worse.

Each method used 152,156,160 reports across 19,019,520 fresh
starts. Select trains eight new entries with two table updates
per report. It calls four frozen senders and two new readouts
per training row, then only the chosen pair and its readout
per held row. A fixed route uses two senders and one readout
throughout. Direct uses one lookup. Parity uses two senders,
the old reader and its new table. Each new table also keeps
a vote total and a conflict count. Keeping both C86 solutions
requires both frozen networks. No new C86 training was run.

These are logical costs. The CPU run cached the frozen messages
on 16 inputs and batched independent subsets. Across methods,
fitting and freezing took 25.25 CPU seconds and scoring 2.06.
[Timings](/home/user/data/research/column/exp_00088/001_transfer_pairs/resources.json) · [Metrics](/home/user/data/research/column/exp_00088/metrics.log).

A next test could compare opening a third route after conflicts
on both readouts with opening it on the same number of unrelated
tasks. A clean practice table can still conceal the need for it.

## Reproduce

CPU, Python 3.12.3, NumPy 2.4.2. Plan `e2287356` preceded code.
Run `make run verify OUT=/tmp/c88-new` with pinned C86 evidence.
[Seven tests](/home/user/data/research/column/exp_00088/tests-after.log)
passed before and after. Self-review used
[separate set counts](../dev/check_transfer_pairs.py) to
[reconstruct](/home/user/data/research/column/exp_00088/verify.log)
each prefix, final choice and forecast, including the digests
of all 19,019,520 episodes. A
[repeat](/home/user/data/research/column/exp_00088/compare.log)
matched summary, evidence and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00088/browser.log)
verified 21 aggregate views and 6,816 examples at three widths.
