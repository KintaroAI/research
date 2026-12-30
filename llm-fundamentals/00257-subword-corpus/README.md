# F257 · Exact TinyStories subwords

**Passed on all three splits** · [Plan](../tasks/00245-subword-corpus.md)
· [Driver](../dev/subword_corpus.py) · [Tests](../dev/test_subword_corpus.py)
· [Independent audit](../dev/audit257.py) · Source `fce733b8` · `exp/00257`
· [Verified counts](/home/user/data/research/llm-fundamentals/exp_00257/001_corpus/verified.json)

**The 10,000 text IDs preserved every source byte.** Each subword
covered 4.11–4.13 bytes on average across the open [F146](../00146-story-depth/README.md)
streams. We required at least two bytes per token on each stream
to break even with little-endian uint16 storage.

| Split | Original bytes | Text IDs | Bytes per ID | Packed bytes | Unused text IDs |
|---|---:|---:|---:|---:|---:|
| Train | 1,638,400,001 | 396,669,301 | 4.1304 | 793,338,602 | 307 |
| Validation | 524,289 | 127,574 | 4.1097 | 255,148 | 6,204 |
| Report | 8,388,609 | 2,029,270 | 4.1338 | 4,058,540 | 2,192 |

Together, 1,647,312,899 input bytes became 398,826,145 positions,
24.21% of the byte sequence length and 48.42% of the raw file size.
The three most common training pieces were `'.'` (28,424,617), `','` (17,291,860) and `' the'` (14,083,760).
The verified counts include full histograms in text ID order.
The shared tokenizer costs 680,947 bytes, its separate hexadecimal
piece list 156,973 and the three offset tables 607,740. These
files and the audit records are outside the packed payload.

## Fit and checks

We fit ByteLevel BPE twice on the same training prefix. Backing up
from 16 MiB to a blank line left 16,776,858 bytes. We used
Hugging Face tokenizers 0.22.2 with regex splitting, all 256 byte
fallbacks, no normalization, no prefix space and no special tokens. Both
fits serialized identically. Blocks ended at the last blank line
within 65,536 bytes, with a UTF-8 boundary fallback and the final
partial story retained. Offset records pair cumulative byte and ID
counts, starting at zero.

All six [setup checks](../tasks/00245-subword-corpus.json) passed.
Fourteen probes covered case, spacing, unseen Unicode, null bytes
and three excerpts per split. Both fits and the reloaded tokenizer
agreed. A direct inversion of the ByteLevel alphabet recovered the
original bytes. The checker rejected altered text, an incorrect
in-range ID, a query ID and an internal symbol ID. IDs 10,000–10,001
remain available for requests and 10,002–14,097 for learned symbols.

The writer checked every block against the input. After reloading,
the saved tokenizer reproduced the first, quarter, middle, third-quarter
and last blocks on each split. A separate pass with NumPy and
the saved hexadecimal table reconstructed the pinned F146 SHA-256
hashes, checked all boundaries, recounted every ID and reproduced
the storage decision without importing tokenizers. Three CPU tests
passed, including a synthetic negative result. Both shared test suites passed.

## Scope

This qualifies a text representation for comparing recursive
summaries. No predictor was trained or scored. The closed exam
stayed sealed. The same token window now spans a different amount
of text. Measure context distances in both bytes and subwords
when comparing retrieval, and normalize predictive loss by source
bytes across tokenizers. Reuse these block boundaries for exact
reproduction. Encoding a new fragment can change pieces near a cut.

## Reproduce

Use the [Makefile](Makefile) and `dev/venv` with tokenizers 0.22.2
and NumPy 2.4.2. Export `CACHE` to the absolute path of the F146 cache
or rebuild it from the original TinyStories JSON files with
`../dev/venv/bin/python ../dev/story_corpus.py "$CACHE"`.
Run on CPU from this directory with a fresh output directory.

```sh
export OUT=$(mktemp -d)
make test preflight
```

Check the setup against the registered gates before continuing.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
