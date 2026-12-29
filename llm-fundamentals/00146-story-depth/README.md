# F146 · TinyStories at a longer training budget

**In progress** · [Plan](../tasks/00134-story-depth.md)

Compare Cross and Dense after 100,000 updates on the same 1.6384B
target bytes. Also match elapsed time, evaluate new stories and
inspect uncurated text. Test controls for context and channel capacity.


[Live training chart](/home/user/data/research/llm-fundamentals/exp_00146/progress.html)

All nine input and measurement tests passed. The first Dense fit
deteriorated between checkpoints at 7,700 and 15,400 steps. A
post hoc diagnostic on the first eight validation rows found 511/512
first-layer block-end queries put over 99.9% of their attention on
a single key at 15,400, against zero at 7,700. The model became
unstable before a shell termination after 28k. Resume from the
25k checkpoint restored all optimizer states. Keep the high-rate
primary comparison. Check learning rate and execution mode in
[F148](../00148-rate-check/README.md) before spending the control
budget. This is an interim record.
