# F285 · Does the key know who gave the puppy to whom?

**Complete · Object passed, roles failed** · [Plan](../tasks/00273-subword-handoff.md)
· [Panel](../dev/handoff_panel.py) · [Retrieval](../dev/handoff_search.py)
· [Study](../dev/subword_handoff.py) · [Tests](../dev/test_subword_handoff.py)
· [Audit](../dev/audit285.py) · Source `a7bd55eb` · `exp/00285`
· [Results](/home/user/data/research/llm-fundamentals/exp_00285/001_handoff/verified.json)

**The adapted Synopsis key matched the right object 80.44% of the time.
Given only two directions for the very same handoff, it scored 49.87%.**
A close vector can lead to the puppy but reverse who gave it away.

## Pull the two decisions apart

Use a 16-ID question such as “Today Tim gave a small dog to Tom
while they were playing at the park.” One of four 64-ID passages
says Tom received a puppy from Tim. The others reverse the
direction, substitute a kitten or change both. To test a single
factor, compare the true passage with just the corresponding rival.
Keep all sentences surrounding the event identical. Test both
query directions and counterbalance the order in which actors appear.

Cross 12 noun rows, 8 actor pairs, 4 grammar combinations and
4 locations. Treat the 12,288 choices as dependent. The intervals
below vary composition by resampling whole lexical rows and actor
pairs 5,000 times. No exact informative query or event occurred
in the checked training or diagnostic fields. Individual words
and backgrounds can be familiar. This is a finite template panel.

| Frozen key or rule | Object | Roles | Four options |
|---|---:|---:|---:|
| Uniform | 50% | 50% | 25% |
| Characters in triples | 48.78% | 67.97% | 33.10% |
| F258 contextual mean | 70.14% | 51.42% | 36.08% |
| F263 Mean | 51.21% | 50.06% | 25.61% |
| F283 Synopsis | 65.67% | 50.11% | 33.03% |
| F284 Shift | 48.66% | 50.20% | 24.28% |
| F284 Next | 81.21% | 50.39% | 41.19% |
| F284 Synopsis | 80.44% | 49.87% | 40.76% |
| Verb and names only | 50% | 100% | 50% |
| Complete parser | 100% | 100% | 100% |

F284 Synopsis ranged from 74.72 to 85.61% on objects, 49.33 to
50.42% on roles and 37.63 to 43.46% on all four. Adapting the
writer gained 7.73 points on all four over F283, interval
3.17 to 11.74. Both mention orders gave the same 49.87% on roles.
Character triples got 85.94% in the same order and 50% reversed.
Even Next, trained on the adjacent text, matched objects.
The corpus selection and batching still used story metadata.

## Can we recover the handoff?

Repeat the exact noun in the query and Synopsis reaches 99.29%
on objects and 50.95% on roles. Remove the background instead and
the scores are 85.31% and 50.11%. Do both and role accuracy is
62.27% for the same order and 37.73% when reversed. These tests
measure access by cosine. A direction might survive in a form
requiring a different readout.

The adapted reader never recovered all the arguments. Attach the
original F263 detail packet to each address instead. Correct
selection **and** intact arguments reached 17.28% versus 10.53%
drawing an address at random with the same reader. The original
reader itself retained the arguments in just 15.07% of long
passages and 69.14% of queries. Wrong addresses and damaged
detail are separate failure modes.

## Reproduce

Use the 4090, frozen inputs listed in [Makefile](Makefile)
and a new output directory. Keep the closed exam sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Confirm [requirements](../tasks/00273-subword-handoff.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Seven tests, source and token checks, frozen replay, all four CPU
recounts and both shared suites passed. No new model fitting.
