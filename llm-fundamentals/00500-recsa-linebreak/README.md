# F500 · A line break changed the signal but the control still failed

**Stopped before testing distant answers.**
[Plan](../tasks/00488-recsa-linebreak.md) · [Checks](../tasks/00488-recsa-linebreak.json)
· [Verified controls](/home/user/data/research/llm-fundamentals/exp_00500/001_linebreak/verified.json)

With one newline at each story boundary, Dense solved **5 of
64 short pairs**, up from zero. The model with two local layers
first solved one. Every other reader still scored zero. We
needed at least 16 from a reader with global access. Changing
these separators alone did too little to qualify the question.

The strict count hides an interesting change. With one newline,
**every short pair moved Dense's preference in the matching
direction**. The median shift rose from 0.020 to 0.428 bits.
A shift helps only if it overcomes the reader's preference
for one of the names. Both versions must favor the correct
name to count. Only five did.

In [F495](../00495-recsa-storytime/README.md) a teacher asked
a child to read a book and then thanked the child by name.
We tested one possible explanation for that study’s failed
control. Its blank lines matched the document breaks in the
training stream. Here we used the same teacher, child, intact
stories, name pairs and wording. We deleted **one ID 198**
before the book and **one ID 198** after it. This also shifted
the positions of the story and final question, so changes cannot
be attributed solely to having learned a document boundary.

## Which answers changed?

Each comparison uses 64 story pairs. Double uses F495’s two
newlines per boundary on this device. Single uses one. Changes
are percentage points with paired 95% percentile intervals.

### Short

| Reader | Double | Single | Gained | Lost | Single − Double |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 0 | 5 | 5 | 0 | +7.8 [+1.6, +14.1] |
| TTTT | 0 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] |
| LLTT | 0 | 1 | 1 | 0 | +1.6 [+0.0, +4.7] |
| TTLL | 0 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] |
| LLLL | 0 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] |

### Near

| Reader | Double | Single | Gained | Lost | Single − Double |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 49 | 42 | 8 | 15 | -10.9 [-23.4, +1.6] |
| TTTT | 58 | 45 | 1 | 14 | -20.3 [-29.7, -10.9] |
| LLTT | 57 | 50 | 2 | 9 | -10.9 [-18.8, -3.1] |
| TTLL | 47 | 37 | 11 | 21 | -15.6 [-29.7, -1.6] |
| LLLL | 45 | 50 | 13 | 8 | +7.8 [-3.1, +18.8] |

Short wins by name pair, out of eight per column.

| Reader | Lily Lucy | Sara Rose | Anna Emma | Mia Amy | Tom Sam | Ben Max | Tim Bob | Jack John |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 0 | 0 | 1 | 2 | 1 | 0 | 1 | 0 |
| TTTT | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| LLTT | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| TTLL | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| LLLL | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## How much did the name matter?

Short answers only. Influence is half the change in log₂
odds after switching the name. A positive sign points toward
the matching answer. Small values can include rounding.

| Reader | Positive double | Positive single | Median double | Median single |
| --- | ---: | ---: | ---: | ---: |
| Dense | 50 | 64 | +0.0197 | +0.4283 |
| TTTT | 35 | 34 | +0.0035 | +0.0070 |
| LLTT | 34 | 34 | +0.0016 | +0.0056 |
| TTLL | 25 | 21 | -0.0032 | -0.0113 |
| LLLL | 31 | 14 | +0.0000 | -0.0148 |

For Dense the smallest single-break influence was +0.214 bits.
The largest double-break influence was below 0.1 bit. These
are descriptive measurements from the fixed control panel.
The threshold for an admissible long-distance test was fixed
before scoring, and did not depend on these shifts.

## Which cues qualified?

Each reader had four layers. L means exact causal attention in
the current 128-subword block and its predecessor. T means
eight-way chronological tree search. Use DenseLong and
LearnedLong from [F435](../00435-recsa-length/README.md) and
the two mixed readers and LLLL from
[F480](../00480-recsa-layerwise/README.md). Keep all weights
frozen, the terminal 16,384-update checkpoints, 1,024-position
rows, and the [F495 story assignment](../00495-recsa-storytime/README.md).

* **Short** asks for a name at position 118 after a complete
  80–108 subword book. The question moved from positions
  274–300 to 272–298. Every reader could reach that name.
* **Near** uses the 64 longer stories but places the name
  seven subwords before the question. All five readers cleared
  the 16-pair minimum. No global reader reached both 32 Near
  and 16 Short.
* **Blind** gives no name. The two scores for each alternative
  matched exactly across the identical versions. There were
  no pair wins, on either layout.
* **Long** keeps the name at position 118. The new question
  positions would be 640–918 instead of 642–920, still
  beyond four local blocks. We verified the structure and
  stopped before scoring this condition, including LLLL.

Every body matched the original report bytes and both candidate
answers matched the tokenizer. Across all 512 prompts the only
input changes were the two deletions and two additional padding
positions. Neither name appeared inside the book. A literal
copy worked whenever the name was visible. Changing the masked
answer and subsequent tokens on eight cases per control and
reader preserved every forecast. Intervals here use 5,000
paired story resamples within name pair, seed 4952.

## Replication

Both separator layouts were evaluated on the same RTX 4090.
Replaying the original RTX 3090 controls changed one LLLL Near
win from 46 to 45. Short and Blind wins were identical. One
of 24 earlier archived pairs changed on TTTT. Both changes
were within the predeclared device tolerances.

A fresh process regenerated every array and the two score
files agreed byte for byte. An independent CPU audit recovered
the original frame from the Markdown plan, checked each deletion,
and recounted the choices, paired intervals and failed gate.
Four focused CPU tests and both development suites passed.

Use source `818d88e3`, the [Makefile](Makefile), F146 cache
and listed archives. From this folder run the following to
reproduce the stopped comparison.

```sh
export CACHE=/path/to/F146/cache
export OUT="$(mktemp -d)"
make test preflight
# After the failed Short gate, repeat only the controls
make verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Code · [Two-ID check](../dev/linebreak_panel.py)
· [Runner](../dev/recsa_linebreak.py)
· [Tests](../dev/test_recsa_linebreak.py)
· [Audit](../dev/audit500.py)

These controls reuse the same frame and name pairs. They do
not show whether distant evidence survives in natural language.
Retire this frame for comparing long-distance reach.
