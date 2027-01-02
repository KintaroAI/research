# F662 · Find the right transfer from a cue, then answer about it

[Try a cue across all 64 archives](/home/user/data/research/llm-fundamentals/exp_00662/001_cues/index.html) · [Plan](../tasks/00650-e5-cues.md) · [Outputs](/home/user/data/research/llm-fundamentals/exp_00662/001_cues/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Passed on this grammar.** Without the correct event address, the
Aligned index and reader solved **418/512** combinations across both
wordings. That retained 94.6% of the 442 solved when given the event
in [F656](../00656-e5-mixed/README.md). Exact E5 put the correct
passage in its first four on **8,189/8,192** requests but picked it
first just 4,357 times. Disambiguating a small set is worth testing.

For example, in the first archive the question “Who gave the red box
to Sarah?” retrieved “Mark received the red box from Sarah.” with
E5. The index keyed by person, color and role selected “Alice gave
the red box to Sarah.” Both events mention Sarah and the red box.
Sarah's role separates them.

## How the addresses were hidden

Split all 4,096 F656 events across 64 archives of 64, shuffling local
positions. Every person participates four times per archive, with
four partners, once per color and role. Every one of the 128 questions
is asked in every archive. Each question has 16 different answers,
each correct exactly four times. A fixed guess per question achieves
6.25% answer accuracy. The archive boundary is supplied.

The writer uses the learned Aligned token readout on each E5 event.
A hand-written grammar converts the predicted tokens to two postings
per event. A question gives one name, color and known role, and asks
for the other person. Look up that key, abstaining on a miss and taking
the first local record on a collision. The reader sees the selected
record and the same before or after prompt as F656. Replay only its
archived response for that exact record and prompt. Exact E5 uses the
query embedding against all records. Both use the same frozen reader.

## Results

Address counts the first choice. At four counts coverage in the first
four available candidates. Correct requires the right name. Grounded
requires both the name and the right record. Each panel requires all
eight grounded answers for one pair, color and wording family. Joint
requires both families, all 16 answers. All columns use Aligned reading.

| Selector | Address /8,192 | At four | Correct | Grounded | Panels /1,024 | Joint /512 |
|---|---:|---:|---:|---:|---:|---:|
| Original text keys | 8,192 | 8,192 | 8,095 | 8,095 | 943 | 442 |
| Aligned keys | 8,099 | 8,126 | 8,017 | 8,017 | 919 | 418 |
| Prior keys | 7,189 | 7,502 | 7,131 | 7,131 | 459 | 122 |
| Exact E5 | 4,357 | 8,189 | 4,288 | 4,288 | 6 | 1 |
| Remove role | 4,086 | 8,135 | 4,033 | 4,033 | 15 | 1 |
| Remove color | 4,076 | 8,126 | 4,030 | 4,030 | 7 | 0 |
| Reverse cue role | 13 | 34 | 0 | 0 | 0 | 0 |
| First local record | 128 | 128 | 256 | 127 | 0 | 0 |

Even with 99.96% E5 coverage at four, all sixteen first choices rarely
worked together. Aligned had 66 empty lookups and 65 ambiguous ones.
The readout produced 25 events with a repeated name. There were no
malformed events. Prior had 642 empty and 615 ambiguous lookups.
Prior reading with its own index solved 122 joint combinations.
Full text reading at Aligned addresses solved 418. With text keys and
text reading the result was 483.

Aligned gained 300 complete combinations over Prior keys and lost four.
The paired 95% interval was +46.48 to +68.75 percentage points.
Against E5 and against omitting role it gained 417 and lost none
(+71.68 to +89.65). Against reversed roles and omitting color it
gained 418 and lost none (+71.88 to +89.84). Against text keys it
lost 24 and gained none (−8.40 to −1.76). We resampled the two casts
independently 20,000 times with seed 662, keeping the fixed outcomes
and both colors. This measures cast sensitivity on these archives.

## Verification and limitations

The gate reproduced all F656 passage vectors and baseline counts.
Every true key selected exactly one event, the opposite role always
changed it, and reshuffling preserved identity. The independent audit
verified unrestricted reader outputs, cue balance, posting lists,
all 524,288 E5 comparisons and paired outcomes. There were no E5
fourth-place ties. The role index had 8,192 postings, with 8,192
candidate visits over all requests. The two reduced-key controls
visited 16,334 and 16,384 postings. These figures exclude the cost
of producing the writer outputs, encoding and storing the index.

We supplied the archive, a restricted question grammar and a hand-coded
interpretation of decoded slots. All participants were familiar.
This is an offline composition of two verified operations. It does
not establish automatic role discovery, long-stream search latency or
open-language reasoning.

Use the [Makefile](Makefile) with the F656 archive and pinned models.

```sh
make setup check OUT=/tmp/cues-new
make rank score audit page OUT=/tmp/cues-new
```

The offline viewer was added after the experiment. It checks the
archived rankings and replayed answers. Browser verification covered
all 196,608 selector, reader and question combinations, with layout
and navigation checks at eight widths.
