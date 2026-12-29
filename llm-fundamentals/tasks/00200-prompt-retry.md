# F212 · A few exact reads when a question arrives

**29 December 2026** · [Budget](../../ATTENTION_BUDGETS.md)
· [F195 name probe](../00195-tree-recall/README.md)
· [F189 reader](../00189-search-transfer/README.md)

F203 recovered a dense answer for one archived query. Can a real
reader recover a detail when the keys it has stored were already
changed by approximate attention? Give it an explicit request.

## A caller who knows when to ask

Freeze both F157 Dense checkpoints. Use F195's 128 medium and
128 longer stories and check trimming suffix padding at 2048
against the 8K results. A signal arrives at the last query before
the second name. It gives no spelling, earlier location or length.
Score all four candidates from past bytes only.

Local uses the causal current block of 128 and the previous block.
Search uses F189 Key with exceptional keys, remaining means and
four exact leaves per shared 32-byte tile. Keep all K/V. Run each
arm from scratch through all four layers. Compute the ordinary
cheap outputs, replacing some before the output projection with
exact causal reads over that layer's own K/V. No dense repair of
earlier approximate states. Dense throughout is the reference.

* Base gives no extra reads. Ask reopens four starting at the signal.
* Stale spends four reads starting 64 positions earlier. This is
  a location control that would require advance notice.
* First opens only the initial query. Before opens the previous
  four. Late spends four starting one position after the signal.
* Warm processes the previous 16 and the four requested queries.
  Charge all 20 including the extra attention on the past.

Report routine and exceptional legal and allocated score pairs,
raw cache cost, wall time and peak GPU memory. Each additional
rectangle is at most 20 by n per layer and head. At most O(log n)
such requests over n arrivals retain O(n log n) total work at
fixed width. Requesting every position is quadratic.

## Decision and checks

Search Ask must reach 80% of Dense paired wins at 256–511 bytes
on both starts, with positive lower 95% bootstrap bounds against
both Base and Stale. Use seed 212, 5,000 shared whole-story draws.
Any valid miss fails. Report ceiling effects, other arms, signed
influence and longer gaps descriptively. One request per story.
The far cases remain below 2K. No automatic gate or speed claim.

Recover F195 Dense paired outcomes. Verify Search against F189
on pilot rows. Check suffix edits on every arm, compare against
direct exact reads and independently verify all name scores.
Use synthetic tests including a case where raw stored keys have
already changed. Stop on failed admission, nonfinite values or
15 minutes per command. No training or closed exam.
