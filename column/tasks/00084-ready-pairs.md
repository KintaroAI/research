# 00084 · Should readers wait for four informative positions?

**28 December 2026** · [C93](../00093-ready-pairs/README.md) · [C90](../00090-hidden-logic/README.md) · [C86](../00086-shared-pairs/README.md)

C90 discovered 88/96 input quartets. Every missed position
flipped before the deadline but first changed its reader's correct
answer after scene 256. On a clean one-bit walk each informative
position has to be relevant. With four known relevant inputs,
could a reader decide when it knows enough? One slow reader might
hold back all the others and leave their output tables incomplete.

## Only change the timing

Keep all twelve C90 starts, including the raw walks, addresses,
hidden functions, lotteries and open probes. Add twelve independent
starts 9301 through 9312 from the same generator. Each layout
begins at a random 24-bit input and changes one uniformly selected
bit per step through 1,024. Each adjacent pair on a hidden ring of
eight positions supplies an independently signed indicator of one
random two-bit pattern. Each reader predicts the XOR of two such
answers two positions apart. No pretrained reader, supplied
connection, lower target, flip index, future answer or probe feedback.
Predict first, then get one correctness bit per reader every scene.
Recover the answer from the bit and the guess. No replay.

Through discovery, count changes of each raw bit coinciding with
each reader's own answer changes. Predict zero before output
practice. Use the highest four counts, with C90's lower-position
tie break. Keep counting through the common boundary.

- **Clock** ends discovery after 256 scenes. Require exact C90
  reproduction for both architectures on every prior layout.
- **Ready** lets each reader announce once, just after observing
  an answer change associated with a fourth distinct raw position.
  End discovery after the first scene at which all eight have
  announced. If this has not happened at 768, force the boundary,
  call it a timeout and leave 256 scenes for sender lessons. The
  two-layer method would then have no output practice. Do not
  declare unready readers ready.
- **Reassigned** uses every nonidentity cyclic shift of the 12
  Ready times within each group in increasing seed order. Shift j
  takes the time at index i+j modulo 12 for layout i. This gives
  11 comparisons with exactly matched total discovery scenes and
  output opportunities per shift. Use the other layout's time only.
  Score each shift and compare their arithmetic mean. This is a
  retrospective control requiring a bank of other Ready runs.

Run **Demand** and **Direct** at every boundary on the same inputs.
Demand requests the six pairs of each quartet and uses C90's
minimum demand, total demand and fixed lottery to choose two.
Merge identical pairs. Fit each sender for exactly the next 256
scenes using one change bit from its first subscriber. On pair
changes count mismatches over the five genuine two-input functions
up to sign, including XOR. Resolve ties in C90 order. Orient each
table to zero at the boundary pattern. For the remaining scenes
learn a four-entry reader vote table over its two sender outputs.
Direct starts its 16-entry raw quartet table immediately after the
same discovery boundary. Both use signed votes with zero for ties.
This keeps each budget at 1,024 scenes. The sender teaching rule
still assumes the upper XOR relationship and isolated changes.
The number of relevant inputs and synchronized stages are supplied.

Charge all upper feedback, raw observations, rankings, pair
requests, sender lessons, calls, votes, indices, persistent and
training table sizes, and CPU work. For Ready count one bit
per announcing reader and eight deliveries of a common go signal
at the decision, one ready flag per reader and a shared count.
Charge first-positive tests on count updates and waiting in
reader-scenes from each local announcement to the common decision.
This is an addressed synchronous channel. Count its shared timing
assumption. Price the schedule provided to controls separately.
Hold even Direct for all readers in Ready so it receives the
same selected inputs. No claim that Direct requires synchronization.

## Score and decision before running

Use C90's evidence and functional criteria. A solved reader has
the correct quartet, every output entry visited and all 16 truth
assignments correct. Also check the union with chosen positions,
agreement without full coverage, exact lower functions up to sign,
rule ties and each failure stage. Count false readiness against
actual input support. Report complete support followed by unsolved
forecasts, and claims of complete output coverage or zero probe
errors despite a wrong function. These checks never change a vote.

Record live errors every 128 scenes. Check frozen errors and
coverage after 256, 512, 640, 768, 896 and 1,024, at the discovery
boundary and after 0, 64, 128 and 256 output practice scenes when
available. Use the same 512 recipients and 512 independent donors
per layout for each method. Check disjointness within layouts.
At the end swap the full message vector, require both answers right
on donor conflicts, and flip one sender at a time to test subscribers
and off-route effects. Separate diagnostics from online computation.
Stratify by earlier, equal and later boundaries versus scene 256.
Report every failure, including on new layouts.

- Credit matching the wait to the stream only if Ready Demand
  solves strictly more readers and makes strictly fewer frozen
  mistakes than **both** Clock and the mean of Reassigned in
  **each** of the reused and fresh groups. Ties are inconclusive.
  Also require no more total live errors than Clock in either
  group for a live recommendation. Apply the timing comparison
  separately to Direct. Do not assume a two-layer advantage.
- Keep C90's strict separate goal for Ready Demand. Every layout
  needs all eight readers solved, zero recipient errors, no false
  readiness or timeout, all donor conflicts handled, every
  subscriber responding and no off-route changes. Fewer than
  1,800 conflicts leaves the intervention test inconclusive.
- CPU only. Stop for leakage, input or timing mismatch, broken
  controls, failed reconstruction or a differing repeat of
  evidence, scores or viewer. No tuning or closed exam.
