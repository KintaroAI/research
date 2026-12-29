# F149 · TinyStories at one fifth the peak learning rate

**Running · 29 December 2026** · [Plan](../tasks/00137-story-rate.md)

Check that full attention learns reliably before comparing the original
Cross architecture with it. Both low-rate F148 controls and all 12 setup checks passed.
[Provisional curves](/home/user/data/research/llm-fundamentals/exp_00149/progress.html).

Dense 1461 fell to 0.75373 bits/byte at 50,000 updates, then
deteriorated to 3.73986 by 70k. The registered stop takes effect
after the first pair. [F154](../00154-story-small-rate/README.md)
will test a smaller amplitude on both readers.
