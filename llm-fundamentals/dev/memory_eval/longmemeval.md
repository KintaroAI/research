# LongMemEval S · offline adaptation

Use the [authors’ cleaned S release](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f)
(MIT, 277 MB). From the repository root, fetch once outside Git.

```bash
root="$HOME/data/research/memory-eval/sources/longmemeval"
(
    set -e
    rev=98d7416c24c778c2fee6e6f3006e7a073259d48f
    file=longmemeval_s_cleaned.json
    mkdir -p "$root"
    cd "$root"
    curl -fsSL "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/$rev/$file" -o "$file"
    echo "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442  $file" | sha256sum --check
)
```

Run retrieval for the first two questions offline, then check scoring over
all histories. Whole sessions can exceed the optional short reader’s context limit.

```bash
file="$HOME/data/research/memory-eval/sources/longmemeval/longmemeval_s_cleaned.json"
./memory-eval run longmemeval --data "$file" --limit 2
./memory-eval run longmemeval --data "$file" --system oracle --system empty -k 6
```

The adapter read 500 independent histories with 23,867 sessions in total.
Each session becomes one dated record with both speakers’ turns. The question
comes after the last session. Calendar days are ordered throughout the release.
Clock times run backward within 211 histories, and in 76 a session time exceeds
the question time on the same day. We keep file order, show only dates and
reject later or out-of-order days. This cannot test within-day clock reasoning.

Only the evaluator sees IDs, question type, turn labels and answers.
Following the [published format](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/README.md#L72-L88),
we map `answer_session_ids` to 890 one-based positions. The first two targets are
52 of 53 and 8 of 45. At depth six the oracle covered all required sessions
on 470/470 answerable cases and the empty control covered 0/470. At depth four
even the oracle covered only 456/470 because 14 require five or six sessions.
The 30 `_abs` rows have nonempty labels but require abstention and have no
retrieval target. Retrieval alone cannot test an answerer’s refusal.

Report this diagnostic separately from official results. The upstream
[retriever](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/retrieval/run_retrieval.py#L202-L210)
indexes user turns and [excludes questions without user evidence](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/retrieval/run_retrieval.py#L370-L378).
Our adaptation keeps all labelled sessions. In 51 answerable cases no target
has a marked user turn. Another 32 have only some targets marked on the user side.
With a reader, the suite checks one reference per answerable case, converting
integers to decimal strings. It normalizes case and whitespace before matching.
This misses valid paraphrases and cannot apply the
[official QA judge’s rubrics](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py).
