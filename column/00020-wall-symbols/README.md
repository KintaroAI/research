# 00020 · Can one symbol describe two hidden walls?

**In progress · 2026-12-27** · [Plan](../tasks/00011-wall-symbols.md)

## Goal and hypothesis

Can two small learners discover a useful symbol system before a command arrives?
Nearest-prototype competition might preserve all the information a channel can carry
on a small local input. Giving the same sender one distracting pixel may consume
capacity needed by the task.

## Method

Try two and four symbols and two seeds on a balanced three-by-three cursor world.
Withhold complete board layouts and intervene on messages with learning off. Compare
restored walls and predicted moves to exact channel limits. Run `make test run verify`
on CPU with Python 3.10+ and its standard library.
