# 00018 · Should repeated evidence saturate?

**In progress · 2026-12-27** · [Plan](../tasks/00009-trace-saturation.md)

## Goal

Can a learner recognize ordered cues immediately after a switch and retain both rules
when the second rule always appears at different times?

## Hypothesis

Recording each ordered pair at most once should prevent timing bias from accumulating.
It can also hide differences in the number of repetitions.

## Method

Compare two ways of recording ordered pairs, raw counts and presence. Force a persistent
timing difference in one world. In another world, the rule itself depends on repetition.
Check both after every new lesson. The CPU experiment uses only the standard library.
Run `make test run verify` with Python 3.10+.
