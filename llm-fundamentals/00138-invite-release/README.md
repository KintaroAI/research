# F00138 · Can we call a reader late and release one early?

**Complete · 28 December 2026** · Source `exp/00138` (`bd05756b`) · [Plan](../tasks/00126-invite-release.md) · [Replay](../dev/invite_release.py) · [Reproduce](Makefile)

**Selective invitation followed by agreement saved 38.60%
of forecasts.** It passed all twelve trials. The simpler
rule that always tried both readers and chose after 32
targets also passed, saving 37.50%. Combining invitation
with that immediate choice saved 43.04% but missed the
loss margin twice.

[Inspect a trial](/home/user/data/research/llm-fundamentals/exp_00138/001_release/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00138/001_release/summary.json) · [Decisions](/home/user/data/research/llm-fundamentals/exp_00138/001_release/rows.npy)

## Same histories, six ways to predict

Use the final frozen Twice pairs from [F135](../00135-live-arrivals/README.md).
Each trial has 506 open stories and 506 Shakespeare passages.
All trials share those texts and draw from two starting models.
Earlier aggregate scores were known. No fitting, source labels in
decisions, training, probe feedback across passages or closed exam.

**Always** starts each 96-target suffix with equal shares
after a 32-target prefix. Reweight by the probability of
each observed character before predicting the next one.

**Rouse** uses [F137](../00137-rouse/README.md) unchanged.
Start the reader with more wins on the final 1,024 updates.
If its prefix loss exceeds the mean plus one sample standard
deviation of its 1,024 pre-update prefix losses, run the other
reader on the entire prefix too. Mix as Always on invitation.
Otherwise finish with the busy reader alone.

**Prefix** and **Agree** from [F136](../00136-wake-style/README.md)
start both readers. Prefix keeps the prefix winner immediately.
Agree mixes until that same winner leads by eight bits on the
suffix alone, counting the crossing target for both. It keeps
both throughout if agreement never comes. Ties favor the first
reader. In the combinations, apply these rules only on invitation.

Require loss within +0.03 bits per character of Always on
each style and at least 35% fewer forecasts on each balanced
trial. Pay 128 forecasts without invitation, or 160 plus
the number of shared suffix targets with both readers.
Each paid prefix is reused. Worst excess is the largest
difference for any one style in any trial. Passes require both
loss and work criteria.

| Rule | Story loss | Shakespeare loss | Worst excess | Forecasts | Saved | Passes |
|---|---:|---:|---:|---:|---:|---:|
| Always | 1.66600 | 2.51157 | 0 | 3,108,864 | 0% | 0/12 |
| Rouse | 1.65715 | 2.53080 | +0.02337 | 2,419,968 | 22.16% | 0/12 |
| Agree | 1.66695 | 2.51225 | +0.00274 | 2,183,085 | 29.78% | 0/12 |
| Prefix | 1.67656 | 2.52822 | +0.02462 | 1,943,040 | 37.50% | 12/12 |
| Rouse + Agree | 1.65789 | 2.53142 | +0.02611 | 1,908,980 | 38.60% | 12/12 |
| Rouse + Prefix | 1.67127 | 2.53707 | +0.03142 | 1,770,816 | 43.04% | 10/12 |

Always, Rouse and Agree passed every loss test and fell short
on work. Compared with Prefix alone, Rouse + Agree made 34,060
fewer forecasts, improved mean story loss and slightly worsened
mean Shakespeare loss. It saved 46.34% on stories and 30.85%
on Shakespeare. The 35% target applies to the balanced probes.

## Where the errors combined

Rouse invited the other reader on 858 of 6,072 stories and
5,904 of 6,072 Shakespeare presentations. After invitation,
Agree used both for 20.43 suffix targets on average.
It kept both to the end on 353 presentations. On **349 of
those 353**, the prefix winner lost the suffix. A late
decision can protect these passages.

A missed invitation is irreversible here. Shakespeare
passage 299, a costly Prefix error in F136, never got an
invitation in twelve trials. Agree alone kept both readers
throughout every time. Skipping the second reader cost
1.34 to 1.97 bits per character on that passage alone.

The following columns show invitations by style and changes
from Always in bits per character. A means Rouse + Agree,
P means Rouse + Prefix. Play denotes Shakespeare.

| Trial | Story calls | Play calls | A story | A play | A saved | P story | P play | P saved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 | 73 | 494 | −0.00790 | +0.01738 | 38.74% | +0.00700 | +0.01753 | 43.00% |
| 01 | 65 | 490 | −0.00901 | +0.01979 | 38.66% | +0.00313 | +0.02962 | 43.14% |
| 02 | 73 | 491 | −0.00755 | +0.02203 | 38.54% | +0.00921 | +0.02622 | 43.03% |
| 03 | 77 | 495 | −0.00750 | +0.01604 | 38.76% | +0.00511 | +0.01863 | 42.93% |
| 04 | 81 | 496 | −0.00817 | +0.01509 | 38.16% | +0.00439 | +0.02563 | 42.87% |
| 05 | 66 | 490 | −0.00807 | +0.02611 | 38.84% | +0.00331 | +0.02965 | 43.13% |
| 06 | 72 | 490 | −0.00808 | +0.02180 | 38.53% | +0.01183 | +0.03128 | 43.06% |
| 07 | 70 | 491 | −0.00841 | +0.02063 | 38.54% | +0.00187 | +0.02529 | 43.07% |
| 08 | 72 | 489 | −0.00893 | +0.02272 | 38.42% | +0.00552 | +0.02656 | 43.07% |
| 09 | 72 | 491 | −0.00885 | +0.02088 | 38.53% | +0.00116 | +0.03142 | 43.05% |
| 10 | 67 | 496 | −0.00716 | +0.01445 | 38.54% | +0.00754 | +0.01647 | 43.05% |
| 11 | 70 | 491 | −0.00774 | +0.02121 | 38.90% | +0.00316 | +0.02758 | 43.07% |

On trial 06, skipping 16 Shakespeare invitations cost
0.02164 across all 506 passages. Immediate choice after the
other 490 invitations added 0.00964, taking the total to
0.03128. Waiting for agreement added just 0.00016. On trial
09, skipping 15 cost 0.01995. Immediate choice added 0.01147
and agreement added 0.00093. These were the only two misses.

This replay measures forecast counts. Both models must remain
available. It gives no timing or storage result. The same
passage can expose the same weakness across trials. Test
unfamiliar probes before assuming the small margins will hold.

## Checks and reproduction

The [plan](../tasks/00126-invite-release.md) at `7822fdff`
preceded scoring. A [separate self-review](../dev/verify_invite_release.py)
recovered busy readers from training losses, matched all
12,144 invitation decisions to the F137 archive and replayed all six
rules target by target. It checked all scores, decisions,
costs, gates and 570 table cells in the offline viewer.
An HTML parser checked the page and [offline Chromium](/home/user/data/research/llm-fundamentals/exp_00138/browser138.log)
opened all twelve panels at six widths. All 22 synthetic tests
passed before and after.

With F135 and F137 archived, run
`make run page verify OUT=/tmp/release-a` on one CPU with
system Python and NumPy. Repeat with `PRIOR` set to the F135
reproduction and `OUT=/tmp/release-b`. Run
`make compare OUT=/tmp/release-a REPEAT=/tmp/release-b`.
Both runs matched byte for byte on decisions, scores and HTML.

[Breakdown](/home/user/data/research/llm-fundamentals/exp_00138/metrics.log) · [Input hashes](/home/user/data/research/llm-fundamentals/exp_00138/inputs.sha256) · [Source hashes](/home/user/data/research/llm-fundamentals/exp_00138/source.sha256) · [Results](/home/user/data/research/llm-fundamentals/exp_00138/results.sha256) · [Verification](/home/user/data/research/llm-fundamentals/exp_00138/full.log) · [Repeat](/home/user/data/research/llm-fundamentals/exp_00138/compare.log)
