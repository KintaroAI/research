# F00050 · Does the suffix tree win on other passages?

**Complete · 2026-12-27** · [Plan](../tasks/00037-new-passages.md) · [Implementation](../dev/new_passages.py) · [Makefile](Makefile)

**Yes, with one consistent weak spot.** On the primary long streams, the
cautious tree saved 0.08161 and 0.08120 bits per character against the better
of two neural memory systems. The advantage persisted on the separate shorter
passages. The joint Transformer and the cheaper neural memory both beat the
tree on average over the first eight characters after switches in every stream.

[Explore the counts behind each prediction](/home/user/data/research/llm-fundamentals/exp_00050/comparison.html) · [Results](/home/user/data/research/llm-fundamentals/exp_00050/summary.json) · [Audit](/home/user/data/research/llm-fundamentals/exp_00050/audit.json)

## What changed

[F00049](../00049-cautious-branches/README.md) chose a rule using the earlier
development passages. Freeze that rule and all the reference models. Change
the evaluation passages. The primary set uses the first 32,768 consecutive
characters from each [F00040](../00040-short-returns/README.md) end test.
The stories are GPT-4 TinyStories (G), and the plays are Tiny Shakespeare
(S). These passages were open tests in earlier work. None of the models
compared here learned from them.

Both trees use the same [F00048](../00048-suffix-tree/README.md) counts of
answers after each ending from zero to eight characters. Start with 1/27 for
each possible answer. Given an ending seen T times with D different answers
and C occurrences of the answer being scored, update its probability from
the shorter ending's prediction p to `(C + w p) / (T + w)`. Skip unseen
endings. The original tree uses `w = D`. The cautious tree uses `w = 8D`,
**eight times the number of different answers**. Both still see eight
characters. With just one observation the cautious tree retains 8/9 of the
shorter prediction and the original retains 1/2.

| System | Training before this test | History | Inference storage |
|---|---|---|---:|
| Original D or cautious 8D | Count S once then G once | Up to eight characters | 37.04 MiB each |
| Pair | Four passes on S then four on G, save both endpoints | Eight plus past errors | 603.88 MiB |
| Hybrid | Same final neural bank, cumulative counts in place of the earlier bank | Eight and four plus past errors | 360.73 MiB |
| Joint | Alternate batches, about 5.33 passes per source | 8–128 characters | 2.14 MiB |

[Pair and Hybrid](../00046-endings-in-context/README.md) each start their
mixture at equal weights. The filter uses only earlier errors and a 1/256
switch probability. Storage covers prediction arrays and routing tables
where needed, excluding temporary tensors. The banks use seed 2742.
The [joint Transformer](../00033-matched-writing/README.md) uses seed 2701,
562,176 weights and 4,096 updates. Its input length, exposure and storage
differ, so it serves as a reference outside the pass criterion. Joint 256
scores its original byte distribution. Joint 27 renormalizes the same logits
over lowercase letters and space. That restriction reduced mean loss by
less than 0.000004 in every full stream.

## Primary result

Both sources stay in order. Visits vary around 512 or 64 characters. Mirroring
the schedule changes which source comes first. Adjacent visits to the same
source continue seamlessly. Burn in eight characters once and score all
65,528 remaining mixed targets, including all switches. The predictors receive
no labels or change signals. Lower bits per character are better. Savings
compare the cautious tree with the better of Pair and Hybrid in each row.

| Stream | D | 8D | Pair | Hybrid | Joint 256 | Joint 27 | Savings |
|---|---:|---:|---:|---:|---:|---:|---:|
| S | 2.90489 | 2.28480 | 2.38752 | 2.46823 | 2.47710 | 2.47709 | 0.10272 |
| G | 1.52773 | 1.33406 | 1.39047 | 1.37501 | 1.60301 | 1.60300 | 0.04096 |
| 512-S | 2.24902 | 1.83050 | 1.91211 | 1.94191 | 2.05338 | 2.05337 | 0.08161 |
| 512-G | 2.25142 | 1.83228 | 1.91348 | 1.94273 | 2.05482 | 2.05481 | 0.08120 |
| 64-S | 2.45073 | 1.96048 | 2.06227 | 2.06474 | 2.15918 | 2.15917 | 0.10179 |
| 64-G | 2.46958 | 1.97284 | 2.06478 | 2.07245 | 2.16577 | 2.16577 | 0.09194 |

Both long gains cleared the required 0.02. The short tests allowed a cost
of 0.02 and both showed gains. The stop condition did not trigger.

## Separate confirmation

Use 12,288 characters per source, yielding 24,568 targets per mixed stream.
Take the final normalized characters of the Shakespeare validation pool and
the start of the normalized GPT-4 stories from data00 rows 10,000–14,999.
These results stay outside the primary decision.

| Stream | D | 8D | Pair | Hybrid | Joint 256 | Joint 27 | Savings |
|---|---:|---:|---:|---:|---:|---:|---:|
| S | 3.10767 | 2.42059 | 2.57249 | 2.59157 | 2.56032 | 2.56032 | 0.15190 |
| G | 1.58640 | 1.37240 | 1.41603 | 1.40679 | 1.62482 | 1.62481 | 0.03439 |
| 512-S | 2.38379 | 1.92045 | 2.02466 | 2.02118 | 2.10821 | 2.10821 | 0.10074 |
| 512-G | 2.37659 | 1.91619 | 2.01691 | 2.01755 | 2.10389 | 2.10389 | 0.10072 |
| 64-S | 2.58886 | 2.05359 | 2.16921 | 2.15047 | 2.21001 | 2.21001 | 0.09687 |
| 64-G | 2.60242 | 2.06168 | 2.17308 | 2.15171 | 2.20749 | 2.20749 | 0.09003 |

Both long margins remained positive. The cautious tree beat the original
on all eight mixed streams across the two sets. Since the counts and context
length were identical, this comparison isolates the effect of giving the
shorter prediction more weight on these passages.

## Where the tree struggled

For each source the next table compares the cautious tree against the better
of Pair and Hybrid on that source alone. The final three columns cover only
the first eight characters after true switches. Primary streams have 71 long
or 509 short switches. Confirmation streams have 25 long or 182 short switches.

| Set and stream | S 8D | S best memory | G 8D | G best memory | First 8, 8D | First 8, Hybrid | First 8, Joint 27 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Primary 512-S | 2.3062 | 2.4084 | 1.3550 | 1.3972 | 4.2401 | 4.0908 | 3.8033 |
| Primary 512-G | 2.3106 | 2.4121 | 1.3538 | 1.3969 | 4.4045 | 4.1493 | 3.8261 |
| Primary 64-S | 2.4345 | 2.5430 | 1.4866 | 1.5309 | 4.2630 | 4.1174 | 3.7339 |
| Primary 64-G | 2.4536 | 2.5499 | 1.4919 | 1.5338 | 4.3985 | 4.1691 | 3.7846 |
| Tail 512-S | 2.4492 | 2.6014 | 1.3920 | 1.4290 | 4.5541 | 4.2421 | 3.8937 |
| Tail 512-G | 2.4407 | 2.5901 | 1.3914 | 1.4267 | 4.7579 | 4.4944 | 3.9190 |
| Tail 64-S | 2.5845 | 2.7317 | 1.5230 | 1.5696 | 4.4520 | 4.3256 | 3.8167 |
| Tail 64-G | 2.5874 | 2.7331 | 1.5356 | 1.5666 | 4.5229 | 4.2633 | 3.7474 |

The cautious tree won on each source separately in all eight streams.
Joint 27 saved 0.44–0.84 bits per character against it in the
first eight after a change. These joins can split words and create histories
that neither source normally produces. Hybrid's short counts also helped
relative to the tree in this slice. A useful follow-up would change only
the switch locations to natural sentence boundaries.

The two orders share the same characters. Both sets use familiar sources
and one trained instance of each system. Short phrases recur. Long suffixes
can reveal material from training, and storage can grow with new endings.
This measures frozen next-character prediction. It leaves continual learning,
opposing rules, semantic reasoning and generation quality open.

## Reproduction and checks

Run `make test run verify page` here with the original F00033, F00042,
F00048 and F00049 archives under `ROOT`. All work used CPU. All 24 tests
passed. The data checks confirmed the [planned identities](../tasks/00037-new-passages.md)
and no exact 128-character matches across the specified splits or between
any mixed stream and training.

Joint reads consecutive blocks of up to 128 inputs at stride 121, scoring
outputs 7 onward with zero-based indices. The last block uses real inputs
only. Every target has at least eight preceding characters and is counted
once. Changing the answer and later inputs preserved earlier distributions
at checked positions. Single-prefix scores agreed within 0.000006 bits.

The second pass reproduced all arrays and summaries exactly. The
[independent audit](../dev/check_new_passages.py) rechecked 450,464 scored
positions including repeated uses of the same texts. It used literal counts,
a probability recursion, float64 one-hot bank inference and padded float64
Transformer blocks. Maximum per-target differences were below 0.000029 bits
for the banks and 0.000043 for Joint. Separate literal-string checks of all
27 probabilities at 128 positions per source per set agreed within
0.00000000000002 bits for both trees. Browser checks covered three screen
widths and all 2,048 interactive character positions.
