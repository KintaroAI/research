# MuSiQue · all supporting paragraphs

Use MuSiQue-Ans v1.0 dev from [Trivedi et al.](https://aclanthology.org/2022.tacl-1.31/).
See [the authors' data and leakage notes](https://github.com/StonyBrookNLP/musique).
The [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) file can also be obtained
from this [pinned mirror](https://huggingface.co/datasets/dgslibisey/MuSiQue/tree/763b65f844118a148e92bb88e7de5cb191b4c5dc).

```bash
(
    set -e
    root="$HOME/data/research/memory-eval/sources/musique"
    mkdir -p "$root"
    cd "$root"
    rev=763b65f844118a148e92bb88e7de5cb191b4c5dc
    file=musique_ans_v1.0_dev.jsonl
    curl -fsSL "https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/$rev/$file" -o "$file"
    echo "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b  $file" | sha256sum -c
)
./memory-eval run musique --data "$HOME/data/research/memory-eval/sources/musique/musique_ans_v1.0_dev.jsonl" --limit 2
```

One case consists of 17–20 paragraphs in file order followed by the question.
Only the title and paragraph body enter the journal. Gold positions come from
`is_supporting` and must match the decomposition's paragraph indices.
Exact matching accepts the primary answer or any supplied alias. This adapts
the evidence task to ranked retrieval. The authors use a different answer and
support scorer. Do not use the hidden test or the unanswerable split here.
The 2,417 histories contain 1,252 two-hop, 760 three-hop and 405 four-hop cases.
