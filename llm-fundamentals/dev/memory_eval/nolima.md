# NoLiMa · offline adaptation

Use the main templates and first shuffled book from the
[authors' release](https://huggingface.co/datasets/amodaresi/NoLiMa/tree/378115b1f136b6ba78f90f78682bc55f70ec3ddd).
See [Modarressi et al., ICML 2025](https://proceedings.mlr.press/v267/modarressi25a.html).
Check the [Adobe Research License](https://huggingface.co/datasets/amodaresi/NoLiMa/blob/378115b1f136b6ba78f90f78682bc55f70ec3ddd/LICENSE)
for noncommercial research use and the [book licenses](https://huggingface.co/datasets/amodaresi/NoLiMa/blob/378115b1f136b6ba78f90f78682bc55f70ec3ddd/haystack/LICENSES.md)
before fetching data. From the repository root, download once outside Git.

```bash
root="$HOME/data/research/memory-eval/sources/nolima"
(
    set -e
    rev=378115b1f136b6ba78f90f78682bc55f70ec3ddd
    mkdir -p "$root/needlesets" "$root/haystack/rand_shuffle"
    cd "$root"
    for file in LICENSE haystack/LICENSES.md needlesets/needle_set.json haystack/rand_shuffle/rand_book_1.txt
    do
        curl -fsSL "https://huggingface.co/datasets/amodaresi/NoLiMa/resolve/$rev/$file" -o "$file"
    done
    sha256sum --check <<'SUM'
b197f5633668be11aa5855144716b3009d6246c5fb05a508c37db0d08303aa99  needlesets/needle_set.json
1f7bdc697141b888565c851e6c34dbd649aaf580280eae92199561c4f0e93dab  haystack/rand_shuffle/rand_book_1.txt
SUM
)
```

Run the first question at both sizes offline. Omit `--limit 2` for all 116 cases.

```bash
./memory-eval run nolima --data "$HOME/data/research/memory-eval/sources/nolima" --limit 2
```

For each test, substitute its one-based arguments and one name from its character set.
Append the sentence to one line in the first 16 or 256 stripped book lines. The
support is that line's one-based position. The answer is the inserted name. A fixed
seed per template and test pairs the name and relative depth across sizes, question
variants and inverse wordings. Each question gets a fresh history. Each size has
32 `onehop`, 20 `twohop` and 6 `twohop2` questions. These labels describe the
inference required from a single sentence.

This is a retrieval diagnostic. The [official evaluation](https://github.com/adobe-research/NoLiMa/tree/cb14780b249fecf2851127b2101a062c1b2c6430/evaluation)
uses token budgets, a placement sweep, model prompts and its own scoring.
Report suite results separately. The repeated background and small set of names
allow shortcuts. Check short-context answers before interpreting long-context failures.

## Hold the actual record fixed

**Use this control for comparisons across archive lengths.** In F611 all ten
original short hits shared an unrelated host word with the query. The longer
sample changed the host. That drop cannot demonstrate forgetting.

```bash
./memory-eval run nolima-fixed --data "$HOME/data/research/memory-eval/sources/nolima" \
  --system notebook --system recent --system random
```

The extra control replaces one of the first 16 lines with the inserted
sentence alone. The 256-record case starts with the identical 16 records.
The same names, sentence and questions recur in both. Positions are early
by construction. Sentence style and length can identify an outlier.
Check short-range success and guard against always returning early or
unusual lines. The pinned `public` workload keeps the original host-line
protocol for reproducibility. Never pool the two panels.
