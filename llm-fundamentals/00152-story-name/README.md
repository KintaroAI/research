# F152 · Does an earlier name change a later prediction?

**Blocked before pilot · 29 December 2026** · [Plan](../tasks/00140-story-name.md) · [Input check](../dev/story_name_inputs.py) · [Selected offsets and evidence](/home/user/data/research/llm-fundamentals/exp_00152/001_names/eligibility.json)

**No reader was scored.** [F149](../00149-story-rate/README.md)
lost the full Transformer by 70k. The pre-pilot amendment required
stable [F154](../00154-story-small-rate/README.md) readers instead.
The first Dense fit went from 1.407 validation bits/byte at 10k to
4.465 at 30k and finished at 3.677 on the report split. One failed
fit rules out admission. Skipping just that checkpoint would remove
the planned comparison with a healthy full Transformer.

## What could be verified

The open data01 shard provides enough eligible examples. Two CPU
implementations reconstructed the same story ids, byte offsets,
edits, right padding and complete inputs for the 512 paired stories
and 32 additional nearby pilot stories. Each first mention and each
candidate at the second mention can take either of two equal-length
names. All earlier training and evaluation shards including unused
tails were excluded after normalizing the text.

| Intervening bytes | Eligible stories | Test | Reserved for pilot |
|---|---:|---:|---:|
| 0–127 | 26,369 | 128 | 32 |
| 128–255 | 16,251 | 128 | 0 |
| 256–511 | 3,415 | 128 | 0 |
| 640 or more | 167 | 128 | 0 |

The file order and selection criteria were fixed before seeing any
model scores. Seven verifier tests passed. The data checks cannot
establish whether either reader can copy a name. Preserve this
intervention for a separately qualified comparison.

From here, with open TinyStories JSON files installed and F154
available at the path in the [Makefile](Makefile), reproduce the
input check without fitting, loading weights or scoring.

```sh
make eligibility OUT=/tmp/rebuild-f152
(cd ../dev && venv/bin/python -B -m unittest test_check_story_name)
```
