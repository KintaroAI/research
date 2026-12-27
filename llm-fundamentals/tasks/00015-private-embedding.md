# 00015 · Does a private byte vocabulary help more than extra rank?

**2026-12-27** · [F00028](../00028-private-embedding/README.md)

F00027 had enough quality only with 28.5% extra parameters. One potential bottleneck is that the
same byte vectors must represent both Shakespeare and stories, for both reading and writing.
Compare three alternatives within 10% of the 1,022,976 original weights.

| Private weights | Parameters |
|---|---:|
| Rank 7 on every block projection | 63,840 |
| Same rank 7 plus its own tied byte embedding | 96,608 |
| Rank 11 on every block projection | 100,320 |

The first pair differ only in the trainability of the tied 256 by 128 table. Start that table as
an exact copy. The last path gives the competing use of a similar budget. Keep all other training,
validation, stop rules and decisions from the [F00027 plan](00014-private-path.md) including the
same fresh-optimizer full-copy reference. Reload that reference and verify its probes. All models
still know when to begin training on stories. No training replay and no source input to the selector.

Use the same quality gate, with 0.15 BPB allowed on standalone and mixed story predictions, plus
0.03 on mixed Shakespeare. Prefer the embedding to extra rank if it passes and its story probe is
within 0.01 BPB of rank 11. Report both even if they miss. If none qualify, test whether the
primary constraint is time to learn by extending the best small candidate with the strongest
control on matched data. One seed and the same development streams make this a screen.
