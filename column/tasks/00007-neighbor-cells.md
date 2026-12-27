# 00007 — Local rules and dynamic programming

**Date** 2026-12-27

**Status** Implemented as a deterministic example and unit tests. See the [walkthrough](../dev/README.md#neighboring-cells-and-dynamic-programming).

## Context

Before building a hierarchy, find the smallest reusable piece that can recognize a patch, send
a short message to a neighbor and predict a consequence. Keep the whole check runnable on a CPU
with the Python standard library. This is a teaching example with known solutions.

## Method

Let one shared competitive cell discover the two recurring 2 × 2 textures in a short strip.
Record which texture follows each adjacent pair, using observed pixels alone. Freeze those tables.
Predict one shorter row from each complete row and repeat. To invert one step, let each site send
counts of compatible partial rows to the next. Use a pass in each direction to recover all and only
the forced tiles. Leave ambiguous tiles unresolved.

## Checks

- Cover all four adjacent pairs with a single five-tile strip. Never pass the generating rule or
  the hidden tiles into the solver. Repeat with the opposite order of discovery.
- Compare forward results and decoded textures on unseen row lengths with a separate rule oracle.
- Compare the dynamic program against exhaustive enumeration for short rows, missing observations
  and contradictions. Show exactly when a single visible tile can resolve the rest.
- Keep the working example, reversible and ambiguous cases, and assumptions visible in an offline
  page. Document which parts were specified by hand and which the cells discovered.
