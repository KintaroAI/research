# 00099 · Can one copy learn the new material on its own?

**28 December 2026** · [F111](../00111-one-learner/README.md) · [F109](../00109-long-absence/README.md)

Through 16,384 F109 updates on GPT-3.5 TinyStories (H), ordinary
GPT-4 stories (G) improved. Shakespeare (S) and G with exchanged
letters suffered even with the original winners. F110 asks what an
extra copy could contribute after all four learned. Can we direct
practice to just one copy? The busiest child after 64 updates
may have a head start. It could also attract old passages it can
no longer handle. Other specialists might be essential for H.

## Common history and one change

Use F109 Table through the first 64 excerpts. Preserve all four
F107 originals from the start. At 64 keep a single updated child
including its moments and clock. Discard the other temporary
changes. Most selects the busiest, Least the least busy. Ties
take the lowest index. Reuse the first 64 decisions and score
those pre-update predictions in both arms. Verify against F109.

For each of the remaining 65,472 H excerpts predict and learn
with that one child unconditionally. Keep the F109 row order,
architecture, optimizer and rate. No rehearsal, source labels,
return cue or test feedback. The starting point is supplied and
the new stream is homogeneous. Automatic admission and returns
during learning remain untested. One seed and two prior orders
share the H data. Keep the closed exam sealed.

## What to measure

After 64, 256, 1,024, 4,096, 16,384 and 65,536 exposures freeze
everything. On F109's 3,072 passages measure bits per character
on the last 96 targets. Let Table 25 invite originals. Add the
copy and use the lowest loss over the first 32 targets, favoring
originals on ties. Test Free access to originals secondarily.

- **Original** uses the original four and no new child.
- **Add** uses the selected original pool plus the updated child.
- **Replace** removes the child's original from that pool and
  always offers the updated version. Other eligibility matches Add.
  This isolates the benefit of keeping the parent when eligible.
- **Alone** uses only the new child, as during practice after 64.

Compare Add against F109 Table at equal H exposures and F110's
Most and Least reconstructed on the same passages. Check both
per-excerpt and mean losses, updates, forecast costs and switches.
Report the cost of four temporary copies for the first 64 as
well as steady storage. Use one GPU per order as in F109.

## Decision

Apply the following to Most with Table access in both orders at
65,536. Add must reduce H loss versus Original by at least 0.03,
stay within +0.03 of Original on each old probe and stay within
+0.03 of F109 Table on H. Require online H suffix loss within
+0.03 of F109 Table too. Report the same gates for Least and any
earlier excursions. If the single child learns H but Add fails,
address inference before adding capacity.

Only claim an early initialization advantage if Most beats Least
on cumulative stream loss through 1,024 in both orders. Only
claim a lasting advantage if Most also improves final Add H by
at least 0.03 over Least in both. The least-practiced control
can differ in prior source, skill and optimizer history. This
policy comparison cannot isolate the effect of update count.

## Verification

Stop for data or provenance drift, nonfinite loss or inconsistent
optimizer clocks. Reconstruct outcomes independently. Require
a clean repeat matching every forecast array and checkpoint
fingerprint. Check controls against F109 and Add at step 64.
