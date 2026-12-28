# F00110 · Is one updated child enough alongside four originals?

**28 December 2026.** [F109](../tasks/00097-long-absence.md) is still
running. Through 4,096 updates, continuing on ordinary GPT-3.5 stories
(H) improved forecasts on H but hurt old probes. Some damage persisted
when the original winners answered. This motivated a separate retrospective
test. The active F109 curves are development evidence.

## Decision before scoring any combinations

Try keeping [F107](../00107-learning-routes/README.md)'s four original
children unchanged at inference and adding one of their updated versions.
I expect the child with the most practice in the first 64 updates to
recover enough H skill. The risk is that a good prefix on earlier text
still lets the changed predictor displace an original with a better
continuation. Count both helpful and harmful displacements.

The primary test uses F109 **Table** training and **Table** access in
each pretraining order SG and GS. Use archived forecasts only. Keep the
other three combinations of Free or Table training and Free or Table
access as controls. Every comparison uses the same assignment of updates
within its F109 trajectory. This test cannot determine how restricting
training to one new child would change that trajectory.

| Rule | Eligible children among four | Additional competitors |
|---|---|---|
| Original | F109 start | None |
| Current | F109 checkpoint | None |
| Most | F109 start | Current version of the busiest child in the first 64 updates |
| Least | F109 start | Current version of the least busy child in the same 64 updates |
| All | F109 start | All four current versions |

For Most and Least, count actual winning updates separately for each order
and training policy. Break ties by lower child index. Lock the ID after
64 and follow its weights at each later checkpoint. Use Table 25's
preferred pair on clear prefixes and all four on close calls, exactly as
in F109. Free always offers all four. Extra candidates always compete,
even outside the preferred pair. These rules price the extra competition
equally for Most and Least. All can spend eight prefix forecasts.

Use one starting character plus the first 32 observed targets to choose
the eligible competitor with lowest cumulative loss. Originals win exact
ties with a challenger, then lower child index wins. Use only that
winner on the next 96 targets. No suffix label, source, spelling or probe
feedback informs any decision. No training, generation, threshold changes
or closed exam. Use only CPU on recorded losses.

## Checks and limits

Compare at 64, 256, 1,024, 4,096, 16,384 and 65,536 updates. Original
supplies the unchanged step-zero baseline. Lower mean suffix loss in
bits per character is better. The last checkpoint decides. Require each
of F109's margins in both primary cases.

1. Lower loss on 512 H excerpts by at least 0.03 from Original.
2. Cost at most 0.03 over Current on H.
3. Cost at most 0.03 over Original **on every old probe**. Report all
   four paired conditions S, S i/o, G, G i/o and the two original end
   probes separately. Count interim excursions.

Call Most sufficient only if all three hold in both orders. Separately
credit the use of early practice counts only if Most also beats Least
strictly on H in both. Equal busiest and least counts or identical
routes make the selection test inconclusive. Report whether All or
Current can meet the same quality conditions. No expansion of this test
based on probe outcomes.

Record selected IDs, challenger wins, switches, gains and harms, storage,
prefix forecasts and one full winner pass. These are inference costs.
F109 still trained all four children. This is one seed with related orders,
an artificial spelling exchange and a change of story generator. Stop
on input mismatch, nonfinite loss, differing intact controls, invalid
costs or failed independent reconstruction. A partial replay is provisional.
Test known cases, independently reconstruct decisions, repeat the CPU
analysis in a fresh directory and check all resulting artifacts.
