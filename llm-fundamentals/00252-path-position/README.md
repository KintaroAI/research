# F252 · Can position codes repair longer prompts?

**Blocked at Dense selection** · [Design](../tasks/00240-path-position.md)
· [Driver](../dev/path_position.py) · [Tests](../dev/test_path_position.py)
· [Selection audit](../dev/audit252.py)
· [Blocked audit](../dev/audit252_blocked.py)
· Source `7d15cae6` · Audit `6b580970` · `exp/00252`
· [Raw pilots](/home/user/data/research/llm-fundamentals/exp_00252/001_position/pilots.json)
· [Evidence](/home/user/data/research/llm-fundamentals/exp_00252/001_position/setup.json)

**Changing only the position codes broke Dense on the original
8K prompts.** With native 8K codes it won four and six of eight
pilot names. Giving those same bytes the codes from positions
8,192–16,383 cut both counts to zero. Ordinary next-byte loss
rose from about 0.78 to 4.27 and 4.29 bits per byte. No extra
text or competing keys were needed to produce that failure.

**None of the three repairs qualified on full prompts.**
Uniform stretching helped most at 16K, but recovered only
one of eight names per start and cost more than 2.7 bits per byte.
At 32K every repair scored zero pairs on both starts. The
selection rule stopped the experiment before any repaired
report evaluation or comparison with Recent or Key4.

## Pilot design

Keep [F249](../00249-path-length/README.md)'s frozen Dense
weights on the same RTX 4090 with BF16 FlashAttention. Take
its eight separate pilot names. For ordinary text take eight
32K segments from open report windows 920–951 and the matching
suffixes at 16K and 8K. Score the same last 8,192 next-byte
targets in each segment at all lengths. These pilot passages
are separate from F249's scored text and name inputs.

The [reader](../dev/crossed.py) adds sinusoidal codes to byte
embeddings. Let r equal the configured capacity divided by 8,192.
Fix that capacity before seeing the prompt. Each rule takes
linear work to prepare its table at this width. None changes
causal access or real token addresses.

* **Native** uses the original position codes at full length.
* **Offset** keeps only the original 8K input and assigns it the
  last 8K native codes at the indicated capacity.
* **Selective** preserves wavelengths up to 512, stretches those
  of 4,096 bytes or more by r and interpolates in log wavelength
  between those endpoints.
* **Wrap** repeats the original 8K codes. This creates identical
  positional inputs at different locations.
* **Uniform** divides every frequency by r.

## Dense results

Each pair of values gives starts 1461 / 1462. A win requires
both full-name preferences to follow the earlier spelling.
Influence is half the swing in log odds, in bits, summarized by
the median over stories. BPB averages ordinary bits per byte
over the eight target windows.

| Capacity | Rule | Wins /8 | Influence | BPB |
|---|---|---|---|---|
| 8K | Native | 4 / 6 | 8.268 / 9.010 | 0.7845 / 0.7762 |
| 16K | Native | 0 / 0 | 0.052 / −0.050 | 5.2853 / 5.6775 |
| 16K | Offset | 0 / 0 | 0.024 / 0.025 | 4.2677 / 4.2923 |
| 16K | Selective | 0 / 0 | 0.213 / 0.033 | 3.8009 / 4.7107 |
| 16K | Wrap | 0 / 0 | 0.028 / 0.062 | 5.3551 / 5.9126 |
| 16K | Uniform | 1 / 1 | 1.322 / 2.435 | 2.7450 / 2.7224 |
| 32K | Native | 0 / 0 | −0.012 / 0.032 | 5.3020 / 4.8337 |
| 32K | Offset | 0 / 0 | −0.022 / −0.037 | 5.5198 / 4.2895 |
| 32K | Selective | 0 / 0 | 0.155 / 0.107 | 5.0437 / 5.7314 |
| 32K | Wrap | 0 / 0 | 0.008 / 0.0002 | 5.0542 / 5.9358 |
| 32K | Uniform | 0 / 0 | 0.144 / 0.430 | 4.6956 / 4.8008 |

A viable rule needed at least two pairs, positive median
influence and at most 1.0 BPB in every start and length. The
original 8K readers passed. Even the best worst-case win count
was zero and the lowest worst-case BPB was 4.8008. The
influence floor alone would have accepted all three repairs.

## Verification and limits

The CPU audit independently recomputed paired decisions,
influence, average losses and the empty set of eligible rules
from the 704 saved full-spelling scores and 176 passage costs.
It checked 408 F249 story alignments and 96 ordinary target
windows. All four rules returned the original 8K codes.
Position tables recalculated on CPU agreed with the independent
FP64 formula within 0.000028 at the sampled positions. All five
unit tests and the final topic suite passed.

The driver saved the raw pilot file then stopped with the
expected prerequisite error. The separate audit records the
best observed worst-case value for each criterion and leaves
all five post-selection checks unmeasured. There was no selected
rule, downstream comparison or report checkpoint to replay.

On these pilots changing position alone is sufficient to
produce failure. Wrap's failure despite reusing familiar codes
also leaves aliasing and competition from earlier history in
play. Eight pilot stories cannot establish performance on
unseen material. A short matched continuation on native 16K
positions would test whether exposure helps while retaining
8K loss. The closed exam stayed sealed.

## Reproduce

Use the [Makefile](Makefile) defaults for archived inputs
and point `CACHE` at the F146 stream directory. From this
directory choose a new output path and run the original setup.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test
make preflight
```

The measured outcome prints `Selected None`, saves `pilots.json`
and raises `No position rule passed all Dense pilot gates`.
For that specific stop, recount the raw pilots on CPU.

```sh
make blocked
```
