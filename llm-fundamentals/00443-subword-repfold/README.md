# F443 · Repeat the summed-key hierarchy on different stories

**Planned** · [Plan](../tasks/00431-subword-repfold.md)
· [Gates](../tasks/00431-subword-repfold.json)

Repeat Wide, Fold and Regroup on the open F376 stories at
gaps 0 and 32. Test a gap of 96 separately where enough of
the earlier story exists to keep the same future words.

## Setup held for a hardware change

The first setup on the 3090 failed the registered .01-bit
mean absolute tolerance for Recent predictions. It measured
.014367 bits. No comparison ran. The replacement setup uses
the original 4090 for all arms.
The gates, data and hypotheses are unchanged.
