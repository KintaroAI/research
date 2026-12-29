# Interpreting the early training failure

The first Dense run became worse than its byte bigram baseline after
a promising start. Diagnose that loss of learning before spending the
remaining control budget on architecture variants.

**Check query and key scale.** [Wortsman and colleagues](https://arxiv.org/abs/2309.14322)
found attention logit growth in small Transformers at high learning
rates. [Zhai and colleagues](https://proceedings.mlr.press/v202/zhai23a.html)
tracked entropy loss during instability. Neither result identifies the
cause in our byte models. In our [diagnostic](../dev/story_attention.py),
use FP64 on eight fixed validation sequences. Evaluate attention over
every legal key at the last query of each block in each first-layer
head. Include all empty slots where applicable. At 2,048 bytes this
means 8 × 16 × 4 = 512 distributions. Calculate entropy in bits and
count how many assign over 0.999 to a single position. Also reconstruct
the attended values against the unmodified reader. Treat these as
post hoc observations, with no causal inference from the association.

**Change one thing at a time.** First test graph capture and learning
rate separately in [F148](../00148-rate-check/README.md). Reserve
the longer comparison for a rate that supports a strong baseline.
Independently consider bounding dot products by fixing the RMS of
each head's query and key before computing the block summaries.
[Henry and colleagues](https://aclanthology.org/2020.findings-emnlp.379/)
normalize the vectors and learn a scale. A simpler proposed variant
keeps the default 1 / √64 multiplier and uses no extra parameters.
Unit RMS bounds exact scores in magnitude by eight, and the same
bound applies to an average of bounded keys. This adds work linear
in sequence length at fixed head size. It does not guarantee useful
attention or stable training. A declared rate, healthy Dense control,
unchanged values, and measured update cost are still required.
