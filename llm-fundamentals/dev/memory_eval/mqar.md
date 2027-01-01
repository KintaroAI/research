# MQAR · bindings over time

[Zoology](https://arxiv.org/abs/2312.04927) asks a model to remember several random
key–value bindings and return each value later. The
[upstream generator](https://github.com/HazyResearch/zoology/blob/main/zoology/data/multiquery_ar.py)
uses a key followed by a value, and scores at subsequent key positions. Filler
can repeat a key by chance. A model must not receive the gold answer as a new observation.

```bash
./memory-eval run mqar --sizes 16,256,4096 --system notebook --system empty \
  --reader llm-fundamentals/dev/memory_eval/example.py
```

Size N means 2N input tokens. Generate eight distinct keys and eight distinct
values from disjoint vocabularies at the start. Sample eight later pair slots
without replacement with weights proportional to the one-based slot index
to the power −0.99. Fill unused tokens from the full vocabulary. The vocabulary
has max(8192, 4N) symbols. Increasing N changes the draw and can change the
vocabulary. Always inspect the visible prefix lengths.

For a previously generated single-pass Zoology batch use `--data FILE.jsonl`.
Each row contains `inputs`, aligned `labels` and `num_kv_pairs`. Convert PyTorch
tensors to integer lists with `.tolist()`. Omit padding and keep ignored labels
as −100. Here is one valid row.

```json
{"inputs":[1,8,2,9,2,7,1,3],"labels":[-100,-100,-100,-100,9,-100,8,-100],"num_kv_pairs":2}
```

A reversible word encoding keeps every token distinct in the notebook index.
Each consecutive pair is one observation. A labeled token at zero-based position
t is the question after t/2 observations. The actual input pair containing the
question is observed only afterwards. Its second token is filler. The original
binding gives the one-based supporting address. The example reader copies the
second word of a matching retrieved pair. This measures external associative
retrieval with string equality. It says nothing about accuracy learned inside
a sequence model. The local generator uses Python's PRNG and a separate layout
for storage, so report its results separately from native token prediction.
