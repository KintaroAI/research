# F503 · Frequency scaling recovered at most 7.3% of the dense loss increase

**Negative on both tests.**
[Plan](../tasks/00491-recsa-position.md) · [Checks](../tasks/00491-recsa-position.json)
· [Frequencies](../dev/recsa_scales.py) · [Evaluation](../dev/recsa_position.py)
· [Fixtures](../dev/test_recsa_position.py) · [CPU audit](../dev/audit503.py)
· Source `9a466edd` · Tag `exp/00503`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00503/001_position/verified.json)

DenseLong used exactly the same weights and all attention pairs
throughout. The 4K reset cost **2.14265** bits per subword. Reading
16K raised it to **5.20259**. Dividing all rotary frequencies by four
made predictions worse. Protecting the fastest frequencies helped
with loss but gave up nine intact paired wins by count.

| Rotary rule | 16K bits | Gap recovered | Lead /128 | Same as 4K /78 | First /256 | Gap /128 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 5.20259 | 0% | 17 | 13 | 0 | 0 |
| Uniform | 5.42410 | −7.24% | 16 | 14 | 5 | 0 |
| Graded | 4.97909 | 7.30% | 16 | 14 | 4 | 0 |
| Bands | 4.98629 | 7.07% | 8 | 7 | 2 | 0 |

Gap recovered refers to ordinary loss above the 4K reset. Lead
has the extra text before both mentions. First counts Lead
answers ranked first in the full vocabulary. Gap interrupts
the story. Strict preference requires both edits correct.

The primary Bands rule leaves the fastest 16 pairs unchanged.
It divides the slowest eight frequencies by four and scales
the others geometrically between them. Graded scales across
all pairs. The plan required 90% recovery, a gain of ten
intact pairs, at least 90% of the 4K count and positive paired
lower bounds. Bands missed the loss target by 2.53764
[2.47383, 2.59805] bits. No variant came within .03 bits
of the reset. Resample all 28 ordinary windows or 128 entire
stories 5,000 times. Use precisely the 14,336 matched targets
in [F492](../00492-recsa-tail/README.md).

For context the 4K-trained tree and Local in
[F480](../00480-recsa-layerwise/README.md) solved 63 and 66
intact pairs at 16K. Both their attention and their training
differ. Zero interrupted wins leave long-distance retrieval
unresolved. Other positional methods, selective attention and
continued training remain possible. This study tested three
direct substitutions and kept quadratic work throughout.

## Reproduce

Run `make test preflight run verify CACHE=/path/to/cache OUT=/fresh/directory`
with the F146 cache and listed archives. The unmodified model
reproduced F435 paired scores and F492 word prices and choices.
Tests verified frequencies and the 4K identity, prefix isolation,
eligibility and thresholds. A separate process reproduced the
forecasts and CPU checks recovered scores and decisions. Both
development suites passed.
