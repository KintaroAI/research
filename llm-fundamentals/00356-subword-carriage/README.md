# F356 · Reopen the children to see the group

**Positive on matched nouns** · [Plan](../tasks/00344-subword-carriage.md) · [Setup](../tasks/00344-subword-carriage.json)
· [Runner](../dev/subword_carriage.py) · [Scoring](../dev/carriage_probe.py)
· [Tests](../dev/test_subword_carriage.py) · [CPU audit](../dev/audit356.py)

After packing 64 subwords and reopening four branches,
the model found another word in the right group **40 times out
of 64**. Projecting the parent directly got 29 and using the
raw parent got 18. Revealing which of the reopened branches
contained the word got 41.

## Same background for every noun

Take all 49,152 edits in [F353](../00353-subword-placement/README.md).
For each of 768 contexts, put its 16-subword phrase into one of
four slots in a 64-subword validation passage. Balance the positions
over contexts. Repeat with all 64 nouns. These deliberately edited
strings can be incoherent.

Freeze each tree. Measure the 32-subword half that contains the
phrase, and separately the entire 64-subword passage. At each depth
select only that parent's stored FP16 vectors. **Direct** applies
the 16-subword projection at a different depth. **Reopen** unpacks
the parent without access to the original children, projects each
recovered 16-subword piece and averages the keys. **Pointer** gets
the address of the relevant recovered piece and uses only that key.

| Training | IDs | Raw parent | Direct | Reopen | Pointer |
|---|---:|---:|---:|---:|---:|
| Copy | 32 | 0.190 / 20.3% | 0.179 / 17.2% | 0.199 / 21.9% | 0.199 / 21.9% |
| Copy | 64 | 0.185 / 18.8% | 0.190 / 20.3% | 0.190 / 23.4% | 0.189 / 23.4% |
| Unpaired | 32 | 0.185 / 20.3% | 0.182 / 17.2% | 0.186 / 15.6% | 0.186 / 15.6% |
| Unpaired | 64 | 0.187 / 20.3% | 0.191 / 20.3% | 0.177 / 17.2% | 0.176 / 17.2% |
| Paired | 32 | 0.213 / 29.7% | 0.262 / 46.9% | 0.478 / 56.2% | 0.478 / 56.2% |
| Paired | 64 | 0.226 / 28.1% | 0.323 / 45.3% | 0.493 / 62.5% | 0.419 / 64.1% |
| Detach | 32 | 0.212 / 29.7% | 0.267 / 48.4% | 0.464 / 57.8% | 0.464 / 57.8% |
| Detach | 64 | 0.222 / 29.7% | 0.308 / 46.9% | 0.492 / 64.1% | 0.468 / 64.1% |

Each cell gives group purity and nearest noun accuracy in the
other set after averaging across the 768 matched contexts.
Both Reopen and Pointer cleared all screens at both lengths.
The key trained on nearby pieces transferred poorly to the parent
without expansion. Direct missed .35 purity at both lengths.

## Check whether the marked piece survived

| Paired length | Token | Entire message | Marked piece | Noun |
|---|---:|---:|---:|---:|
| 32 | 99.9996% | 99.988% | 99.988% | 99.994% |
| 64 | 99.804% | 88.942% | 95.201% | 98.322% |

The 64-ID marked piece cleared 95% by just 0.20 points. Noun
accuracy by slot was 98.65%, 98.06%, 98.06% and 98.51%.
Paired Reopen purity was .4935 against a permutation 99th percentile
of .2178. Retrieval was 59.38% and 65.63% across the two directions.
All eight groups beat chance. Reopening costs two levels of tree
decoding and four projections. A single occurrence gets no chance
to average away the common background. Test that case separately.

## Reproduce

Use 5bf7ddfd with the JSON fix 262090d7. On a 3090 provide F353
and its dependencies under DATA. In this directory use a new OUT,
run `make test preflight`, check the setup against the linked
requirements, admit, then `make run verify`. Both prior keys and
the 64-ID writer and reader matched the archived controls.
The independent CPU check recovered grouping and read statistics.

The initial scoring job wrote all arrays, then failed while writing
a NumPy Boolean to JSON. We closed that run as blocked, converted
the read rates to native floats, added a serialization test and
repeated qualification, inference and verification. All 41 NPZ
files were byte-identical across attempts. Both dev suites passed.
Logs, the first attempt and checksums accompany
`~/data/research/llm-fundamentals/exp_00356/001_carriage/`.
