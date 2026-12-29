# F166 · Do crossed channels learn TinyStories with full attention?

**Training** · [Design and decision criteria](../tasks/00154-channel-stories.md)

Train Dense, Butterfly, Cycle and Fixed on paired 20k schedules, two starts at width 1024 on the 3090 and 2048 on the 4090.

The first Cycle models completed 20k updates. Their preliminary open
report losses are 0.92270 at 1,024 and 0.91881 at 2,048. Dense is
running. Wait for the second starts, other controls and independent
reload before judging the gaps.
