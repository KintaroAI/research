# Optional frozen reader

Use a CUDA GPU, the [F590 environment](../../00590-memory-reader/README.md#reproduction)
and a local copy of Qwen2.5-3B-Instruct in `/tmp/frozen590/Qwen2.5-3B-Instruct`.
Set `MEMORY_MODEL` to use another folder containing the same
[pinned revision](../memory_fetch.py). The reader verifies local files and never downloads weights.
From the repository root, compare the supplied evidence with an empty list.

```bash
llm-fundamentals/dev/venv/bin/python ./memory-eval run bridges --system oracle --reader qwen --sizes 16
llm-fundamentals/dev/venv/bin/python ./memory-eval run bridges --system empty --reader qwen --sizes 16
```

Each request uses [one greedy draft](../reading_assist.py) with a fixed answer-format
example about opening hours, the current question and the retrieved record numbers
and text. The model stays loaded. No predictions carry forward. The first question
includes model loading time. Token counts include the full prompt and generated stop.

Only `UNKNOWN` after trimming means abstention. Other replies go directly to the
suite scorer. Extra words can cost an exact match. Blank, unfinished, multiline
or over-16-word replies raise an error. The draft allows 96 generated tokens.
If the full input exceeds 4,096 tokens the run stops without truncation.
Use a smaller retrieval depth for a separate run or omit `--reader` to measure
retrieval alone. Keep failed runs distinct from refusals.

**Interface check on GPU 0.** The same synthetic backpack question was used
while developing the prompt. Two earlier instructions produced a full sentence
instead of a color. With the fixed example, the reader returned `purple` from
one matching record (159 input and 2 output tokens) and `UNKNOWN` with no
record (148 and 2). This tests wiring only. Qualify the reader on the actual
task with supplied support before attributing answer failures to retrieval.
