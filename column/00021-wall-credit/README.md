# 00021 · Which inputs deserve the channel?

**In progress · 2026-12-27** · [Plan](../tasks/00012-wall-credit.md)

## Goal and hypothesis

Can one binary score after each trial tell a sender what to transmit? Three local
input gates share a limited channel. We expect feedback from movement decisions to
favor gates that retain information about the actual walls.

## Method

Compare genuine feedback with all permutations of the same feedback streams.
Measure restoration, moves and false responses to irrelevant changes on held-out
boards. Compare fresh receivers with one uninterrupted receiver. Use Python 3.10+
and its standard library on CPU. Run `make test run verify`.
