# F353 · Word groups appear most clearly after projection

**Positive on the search key. Negative on the stored message.** · [Plan](../tasks/00341-subword-placement.md) · [Setup](../tasks/00341-subword-placement.json)
· [Experiment](../dev/subword_placement.py) · [Measurements](../dev/placement_probe.py)
· [Tests](../dev/test_subword_placement.py) · [CPU check](../dev/audit353.py)

When every noun appeared in the same surrounding text, Paired's
search key found another noun from the right group **38 times out of 64**.
The 16-subword message it came from got 20. The hierarchy built
from those keys also cleared the purity test. All 50,688 Paired
messages decoded exactly. The search key alone was never asked
to reconstruct a passage.

## Compare exactly the same words

Use the seven frozen [F340](../00340-subword-fork/README.md)
models, the [F350](../00350-subword-grouping/README.md) panels and
[F351](../00351-subword-origin/README.md)'s replacement by “thing”.
Start with 64 familiar single-token nouns in eight human groups.
Put each noun in all 768 contexts, sometimes producing odd phrases.
Average the 768 vectors before centering and normalizing.
Form a hierarchy by merging close groups without seeing the labels.
For 224 pairs from the same category, measure its fraction in the
smallest group containing both words. The other test chooses the
nearest of 32 different nouns from the opposite set. Chance is 12.5%.

| Training | Table | Stored message | Search key | Key, natural | Key, noun hidden |
|---|---:|---:|---:|---:|---:|
| Copy | 0.324 / 42.2% | 0.191 / 20.3% | 0.185 / 20.3% | 0.217 / 26.6% | 0.274 / 31.2% |
| Unpaired | 0.329 / 42.2% | 0.191 / 20.3% | 0.182 / 17.2% | 0.200 / 21.9% | 0.265 / 21.9% |
| Paired | 0.340 / 45.3% | 0.226 / 31.2% | 0.436 / 59.4% | 0.557 / 70.3% | 0.400 / 45.3% |
| Sibling | 0.335 / 45.3% | 0.195 / 20.3% | 0.238 / 29.7% | 0.219 / 32.8% | 0.222 / 23.4% |
| Mixed | 0.339 / 45.3% | 0.197 / 26.6% | 0.349 / 43.8% | 0.350 / 53.1% | 0.274 / 29.7% |
| Fork | 0.342 / 45.3% | 0.211 / 28.1% | 0.392 / 54.7% | 0.432 / 56.2% | 0.334 / 43.8% |
| Detach | 0.341 / 45.3% | 0.227 / 31.2% | 0.480 / 57.8% | 0.538 / 71.9% | 0.393 / 46.9% |

Each cell gives hierarchy purity and other-set accuracy. The table
uses the noun's embedding alone. Stored message and search key use
matched contexts. The last two columns average 24 natural passages
per noun with and without the noun.

## What this establishes

Paired's key purity of .436 exceeded its 99th percentile of .220
under 5,000 label permutations within the two sets. It also cleared
the .35 target and beat Copy and Unpaired by more than .10.
Both directions passed at 62.5% and 56.25%. All eight categories
beat chance. The stored message's purity of .226 exceeded its own
.210 null cutoff, but missed .35, both control margins, breadth
and nearest-word criteria. Word information can be usable without
a clean organization by cosine distance in the stored representation.

Copy and Unpaired lack reliable pairing supervision. Sibling uses
hidden-neighbor prediction. Mixed combines that with pairing. Fork
separates the tasks' heads, and Detach blocks prediction gradients
at the shared tree. Their results are descriptive. None lost the
original noun or an intact natural passage. At most three of 49,152
edited passages failed per model.

This evidence concerns averages across many passages. The vocabulary
and groups were chosen by people. The noun table already has category
structure and natural context alone predicts many groups. These results
cannot tell us whether a single longer summary can be searched this way.

## Reproduce

Use source ece85cd1 on the 3090 with the F340, F350, F351 archives
and their input dependencies under DATA. In this directory use a
new OUT and run `make test preflight`. Check setup against the
requirements and admit before `make run verify`. Original F313
message, key and read arrays matched exactly. The model replay
and independent CPU recount checked all 49 hierarchies, edited
passages and recovery scores. Both dev suites passed. Data and logs
are under `~/data/research/llm-fundamentals/exp_00353/`. The
[offline guide](../dev/tree_memory_browser/README.md) includes the
word trees. Try Paired, then switch between stored message and key.
