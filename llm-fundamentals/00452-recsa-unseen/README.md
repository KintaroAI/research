# F452 · Relative trust transferred, the cheaper index fell short at 16K

**Retention passed for Relative. Added value missed. Bounded missed.**
[Plan](../tasks/00440-recsa-unseen.md) · [Checks](../tasks/00440-recsa-unseen.json)
· [Prompts and scoring](../dev/recsa_transfer.py) · [Evaluation](../dev/recsa_unseen.py)
· [Tests](../dev/test_recsa_unseen.py) · [CPU audit](../dev/audit452.py)
· Source `c94e114e` · `exp/00452`
· [Scores](/home/user/data/research/llm-fundamentals/exp_00452/001_unseen/verified.json)

**The near-versus-remote blend kept at least 90% of each stronger
view on 384 other stories.** At 4K it added 24 combined wins over
averaging [9, 38], but only nine [−5, 23] over displaced blend
weights. Evidence that it tailors its choice to the specific story
is weaker than evidence for using both views.

## A different interruption for every story

Take every F258 name pair outside [F431](../00431-recsa-distance/README.md).
All 384 documents have appeared in earlier intact tests. Their
interruptions are new. Place the extra text before the story or at
a random eligible break within it. In 377 stories this was sentence
punctuation, in seven a uniform fallback. All are open development
cases. Keep the locator, thresholds, reader and controls frozen.

| Extra text | Recent | Copy | Equal | Shift | Local | Relative | Bounded |
|---|---:|---:|---:|---:|---:|---:|---:|
| Before, 4K | 283 | 198 | 260 | 267 | 260 | 270 | 270 |
| Between, 4K | 0 | 179 | 156 | 164 | 153 | 170 | 164 |
| Before, 16K | 284 | 192 | 261 | 252 | 248 | 264 | 264 |
| Between, 16K | 0 | 122 | 110 | 115 | 112 | 118 | 98 |

Counts require both edited names correct. [F450](../00450-recsa-near/README.md)
defines Local and Relative. The latter weights the two vocabulary
distributions according to the strongest match among recent versus
distant mentions. Shift moves those same weights by half a panel,
preserving their distribution by placement. This control could
implicitly reflect differences between the two sets of prompts.
Equal averages the predictions. A remote-only Copy overwrites 49
earlier positions in the reader's last 1,024, retaining 32 recent
IDs. A single word in its place got just 39 and 19 interrupted wins.
Wrong passages gave two and zero.

At 16K Relative gained 11 [−2, 24] combined pairs over Equal
and 15 [2, 29] over Shift. The planned comparison was 4K. Brackets
are paired 95% intervals, 5,000 draws over story identities retaining
the two placements together, seed 4412. No threshold adjustment.

## What the beam lost

| Interrupted | Remote keys | Near keys | Remote scores in beam | Right group, scan | Right group, beam |
|---|---:|---:|---:|---:|---:|
| 4K | 53,227 | 6,763 | 32,311 | 190 | 185 |
| 16K | 245,130 | 6,681 | 46,194 | 132 | 112 |

The eight-branch [F444](../00444-recsa-index/README.md) content
tree used 18.84% of remote comparisons at 16K, losing 20 correct
groups by count. Bounded scored 98 versus 118 interrupted wins.
It needed 107. The count excludes key formation, near search, index
construction and both reader passes. This benchmark built the entire
index at each sole query and also performed full scans as references.
It provides no end-to-end speed claim.

## Verification

Run [Makefile](Makefile) on GPU 0 with F450 sources, F146 CACHE and
a fresh OUT. Use `make test preflight`, inspect and admit, then
`make run verify`. An initial preflight passed unsigned archived
IDs to an embedding. Converting the IDs to long fixed this before
admission. All F450 control mixtures and sampled F445 outputs matched.
Checked the 768 edits, hidden answers and full-beam anchors. Exact
fresh replay, CPU reconstruction of all 1,536 search paths and scores,
paired decisions and both development suites passed.
