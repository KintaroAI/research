# F00110 · Is one updated child enough alongside four originals?

**Complete · 28 December 2026** · Source `exp/00110` (`3162ae5e`) · [Plan](../tasks/00098-one-challenger.md) · [Replay](../dev/one_challenger.py) · [Reproduce](Makefile)

**One challenger kept the new skill but narrowly missed the retention
target.** We added the later version of the busiest child to the four
originals. After 65,536 updates, it beat the four updated children alone
on new stories in both orders. In one order it displaced the original
winner on 16 of 512 respelled stories. Every displacement hurt. The
average loss rose by **0.03453 bits per character** against a limit of
0.03. The other order passed with a worst increase of 0.02655.

[Explore every pairing and checkpoint](/home/user/data/research/llm-fundamentals/exp_00110/comparison.html) · [Scores and checks](/home/user/data/research/llm-fundamentals/exp_00110/summary.json) · [Winner IDs](/home/user/data/research/llm-fundamentals/exp_00110/choices.npz)

## What was preserved?

[F107](../00107-learning-routes/README.md) left four children able to
predict Shakespeare (S) and GPT-4 TinyStories (G), in ordinary spelling
or with **i** and **o** exchanged. SG learned Shakespeare first during
earlier training, GS learned stories first. [F109](../00109-long-absence/README.md)
then offered them 65,536 ordinary excerpts from GPT-3.5 TinyStories (H)
with no further practice on S or G. The winning child learned once per excerpt.

We replayed F109's archived forecasts. **F109 paid to train all four
children.** We only changed which saved versions could answer at test time.
This cannot establish that training a single extra child would work.

- **Original** uses the four initial children. **Current** uses the four
  children after practice. Both are intact F109 controls.
- **Most** adds one current child to Original. Choose the child with the
  most winning updates in the first 64 and lock its ID. Its weights follow
  the recorded trajectory. **Least** adds the least practiced child at
  identical forecast cost. **All** adds all four current children.
- In the primary test, [Table 25](../00102-flexible-routing/README.md)
  governed both training and access. It offers one pair or, on a close
  call, all four. Each **added** candidate always competes, even outside
  the preferred pair. Free offers all four regardless of the table.
  The lowest cumulative loss on 32 observed targets wins. Originals win
  ties with challengers, then the lower index wins. Score one winner
  on the next 96 targets, using the actual preceding characters.

## Which child earned the invitation?

Only prior training wins entered the selection. The IDs refer to
descendants of the two original S and G specialists.

| Training | S0 | S1 | G0 | G1 | Most | Least |
|---|---:|---:|---:|---:|---|---|
| SG Table | 0 | 5 | 56 | 3 | G0 | S0 |
| GS Table | 0 | 11 | 1 | 52 | G1 | S0 |
| SG Free | 0 | 6 | 56 | 2 | G0 | S0 |
| GS Free | 0 | 10 | 1 | 53 | G1 | S0 |

**Final Table results.** Lower loss is better. H gain is Original
minus the indicated rule. H cost is that rule minus Current. Worst old
is the largest signed increase over Original across six probes. The
[plan](../tasks/00098-one-challenger.md) required H gain at least
0.03, H cost at most 0.03 and every old increase at most 0.03. Both
orders had to pass at the last checkpoint.

| Order and rule | H loss | H gain | H cost | Worst old | Probe | Pass |
|---|---:|---:|---:|---:|---|---|
| SG Original | 2.10598 | 0 | +0.46349 | 0 | All tied | No |
| SG Current | 1.64249 | +0.46349 | 0 | +0.67592 | G i↔o | No |
| SG **Most** | 1.63521 | +0.47078 | −0.00728 | +0.03453 | G i↔o | No |
| SG Least | 2.11253 | −0.00654 | +0.47004 | +0.01076 | S i↔o | No |
| SG All | 1.65070 | +0.45528 | +0.00821 | +0.04229 | G i↔o | No |
| GS Original | 2.10251 | 0 | +0.46728 | 0 | All tied | No |
| GS Current | 1.63523 | +0.46728 | 0 | +0.79824 | G i↔o | No |
| GS **Most** | 1.62079 | +0.48172 | −0.01444 | +0.02655 | G i↔o | **Yes** |
| GS Least | 2.07147 | +0.03104 | +0.43624 | +0.00976 | End S | No |
| GS All | 1.64074 | +0.46177 | +0.00551 | +0.04730 | S | No |

Most beat Least on H by 0.47732 and 0.45068. They chose different
versions or children on 475 and 477 H excerpts out of 512. The choice
of challenger clearly mattered for H. No rule passed both orders, so
the early count rule missed its full qualification. All cost more than
Most on H and had a worse maximum old loss in both orders.

## The small number of costly wins

Compare Most with Original on identical excerpts. Each change in loss
is Most minus Original. Wins count uses of the single challenger.
Switches count changes of child ID. A newer version of the same child
can win without changing the ID. Helped and hurt count wins that lowered
or raised loss on the continuation.

| Order and probe | Size | Original | Change | Wins | Switches | Helped | Hurt |
|---|---:|---:|---:|---:|---:|---:|---:|
| SG S | 512 | 2.54587 | +0.01716 | 17 | 8 | 2 | 15 |
| SG S i↔o | 512 | 2.58425 | +0.00283 | 1 | 1 | 0 | 1 |
| SG G | 512 | 2.05916 | −0.20772 | 377 | 37 | 345 | 32 |
| SG G i↔o | 512 | 2.13441 | +0.03453 | 16 | 13 | 0 | 16 |
| SG End S | 256 | 2.59162 | +0.01954 | 12 | 9 | 1 | 11 |
| SG End G | 256 | 1.96271 | −0.17404 | 186 | 16 | 160 | 26 |
| SG H | 512 | 2.10598 | −0.47078 | 474 | 36 | 473 | 1 |
| GS S | 512 | 2.49674 | +0.02055 | 19 | 14 | 3 | 16 |
| GS S i↔o | 512 | 2.57007 | +0.00215 | 1 | 1 | 0 | 1 |
| GS G | 512 | 2.04190 | −0.20101 | 371 | 35 | 338 | 33 |
| GS G i↔o | 512 | 2.06353 | +0.02655 | 15 | 12 | 1 | 14 |
| GS End S | 256 | 2.54985 | +0.02457 | 10 | 10 | 0 | 10 |
| GS End G | 256 | 1.92934 | −0.15504 | 184 | 18 | 148 | 36 |
| GS H | 512 | 2.10251 | −0.48172 | 470 | 54 | 470 | 0 |

On SG respelled stories the 16 wins cost **1.10505** on average within
those wins. The 496 unchanged answers contributed zero. In GS the
corresponding 15 wins cost 0.90608 on average. Ordinary G stories
benefited in both orders. Averaging the two spellings would hide
the regression. Each pair of spellings uses the same base passage.
End S and End G are the unchanged [F64](../00064-local-split/README.md)
open probes.

## When did the limit break?

Most with Table training and access. Every row reuses the same probes.
The 64-update GS result fell short on H gain. From 256 through 16,384
both orders met all three conditions. Only the last SG test missed
retention.

| Updates | SG H gain | SG worst old | GS H gain | GS worst old |
|---:|---:|---:|---:|---:|
| 64 | +0.03138 | +0.00887 | +0.02357 | +0.00439 |
| 256 | +0.05346 | +0.00819 | +0.04248 | +0.00633 |
| 1,024 | +0.07988 | +0.00701 | +0.06711 | +0.01480 |
| 4,096 | +0.12170 | +0.00929 | +0.11448 | +0.00490 |
| 16,384 | +0.24754 | +0.01028 | +0.25353 | +0.01612 |
| 65,536 | +0.47078 | +0.03453 | +0.48172 | +0.02655 |

**Giving all four originals access did not rescue SG.** Below, each row
compares Most with Original using the same test rule. Each challenger
remains eligible everywhere. The last two rows take later weights from
the separate Free training trajectory. In all four SG cases G i↔o
had the largest regression.

| Training / access | SG H gain | SG worst old | GS H gain | GS worst old |
|---|---:|---:|---:|---:|
| Table / Table | +0.47078 | +0.03453 | +0.48172 | +0.02655 |
| Table / Free | +0.46306 | +0.03453 | +0.48293 | +0.02655 |
| Free / Table | +0.47440 | +0.03642 | +0.48142 | +0.02946 |
| Free / Free | +0.46717 | +0.03642 | +0.48263 | +0.02884 |

## Resources and next decision

For 3,072 test excerpts with Table access, Original or Current would run
7,578 prefixes in SG and 7,596 in GS. Most and Least each need 10,650
and 10,668. All needs 19,866 and 19,884. Counting 32 targets per prefix
and one full 128-target winner pass, Most would score 734,016 and
734,592 targets. Free uses four, five or eight prefix forecasts per
excerpt. These are inference costs calculated from the archived choices.

Each child has 562,176 FP32 weights. Most needs 11,243,520 weight bytes,
up from 8,994,816 for either intact group. All needs 17,989,632.
Table adds 326,592 bytes plus its symbol index and threshold. No optimizer
states are needed for frozen scoring. We measured no inference speedup.

**Next proposal.** Require a challenger to win by a margin before it
can displace the best original. Fix the margin on earlier training
prefixes. Compare at identical candidate cost with the present zero
margin and count lost H wins alongside avoided old losses on fresh
passages. A later training test would have to isolate the selected
child. These data share one seed, two related orders and an artificial
spelling change.

## Reproduction and checks

The [plan](../tasks/00098-one-challenger.md) at `445c5ad0` followed the
first F109 observations through 4,096 updates. The new combinations
were scored after that plan. F110 used no probe feedback to adjust
thresholds or child IDs. The closed exam stayed sealed.

From this directory use the topic Python environment with NumPy, the
F109 archive and F102 selector files. Use fresh destinations.

```sh
export OUT=/tmp/f110-first
make test run verify page
make test run verify page OUT=/tmp/f110-second
make compare REPEAT=/tmp/f110-second
```

- [Eight CPU tests](../dev/test_one_challenger.py) cover exposure counts,
  ties, outside-pair invitations, prefix causality, costs and the gates.
- A [separate scorer](../dev/verify_challenger.py) rebuilt the table
  decisions from F102, replayed the first 64 winner choices per arm and
  [verified](/home/user/data/research/llm-fundamentals/exp_00110/verify.log)
  all 737,280 choices and their scores, including the intact controls
  against F109. This is a self-review using separate scoring code.
- A [fresh CPU repeat](/home/user/data/research/llm-fundamentals/exp_00110/compare.log)
  on the same F109 archives matched the JSON, winner arrays and
  [viewer](../dev/challenger_page.py) byte for byte. The
  [browser checks](/home/user/data/research/llm-fundamentals/exp_00110/browser.log)
  exercised 240 selections at each of ten widths from 320 to 1,280 pixels.
  These checks reuse F109's forecasts. They add no training run or
  independent seed.
- A further replay from the independent F109 training repeat
  matched the summary, winner archive and viewer byte for byte.
