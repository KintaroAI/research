# KintaroAI Research

Experimental research artifacts for AGI development.

**Current research plan · [A network of reusable predictors](REUSABLE_PREDICTORS.md)**

Can predictors decide when to participate, learn, protect a skill or connect to another predictor? Start with [temporary branching](REUSABLE_PREDICTORS.md#1-temporary-branching), then test smaller branches, learned connections and recursive composition.

[Associative memory suite](MEMORY_EVAL.md) · `./memory-eval check` · [Reference results](llm-fundamentals/00611-associative-memory/README.md)

Try `./memory --demo --console` · [Notebook guide](CONTINUOUS_MEMORY.md) · [Explore all eight studies](/home/user/data/research/2027-01-01-continuous/index.html) · [Watch a visit change mid-answer](/home/user/data/research/llm-fundamentals/exp_00610/001_pickup/tag/updates.html) · [Portable notebook and replays](/home/user/data/research/2027-01-01-continuous/continuous-memory.zip)

[Frozen language model and compressed memory](FROZEN_MEMORY.md) · [Eight interactive tests](/home/user/data/research/2026-12-31-frozen/study.html) · [Offline archive](/home/user/data/research/2026-12-31-frozen/frozen-memory.zip)

[Improving memory retrieval](RETRIEVAL_STUDY.md) · [Compare 71 experiments and replay a lookup](/home/user/data/research/2026-12-31-retrieval/index.html) · [Offline report](/home/user/data/research/2026-12-31-retrieval/retrieval.zip)

[Recursive attention, search and memory over time](RECSA_STUDY.md) · [Inspect 104 experiments](/home/user/data/research/2026-12-30-recsa/index.html) · [Offline notebook](/home/user/data/research/2026-12-30-recsa/notebook.zip)

[Tree memory, prediction and keeping old messages readable](TREE_MEMORY_STUDY.md) · [Interactive findings](/home/user/data/research/2026-12-30-tree/findings.html) · [Offline guide, source and verification logs](/home/user/data/research/2026-12-30-tree.zip)

[What can a tree of learned summaries remember?](SUBWORD_STUDY.md) · [Inspect the messages and predictions](/home/user/data/research/2026-12-30-subword/index.html) · [Offline study with code](/home/user/data/research/2026-12-30-subword.zip)

[Searching a tree of past tokens](FOLD_STUDY.md) · [Interactive path traces and results](/home/user/data/research/2026-12-29-fold/index.html) · [Offline guide with code](/home/user/data/research/2026-12-29-fold.zip)

[Earlier long-context study](TREE_RESEARCH.md) · [Training curves and memory tests](/home/user/data/research/2026-12-29-tree/index.html) · [Offline copy](/home/user/data/research/2026-12-29-tree.zip)

The [research lab](LAB.md) ranks proposed experiments, checks prerequisites and tracks bounded work. Start with `./lab`, `./lab check` and `./lab benchmark`.

The [research toolbox](TOOLBOX.md) groups methods from sorting, columns, LLM fundamentals and visual motor by the problems they solve. Each entry links to experiments and explains where the method helped or failed.

[Search the research](research_tools/README.md) with `./research find "catastrophic forgetting"` or jump to `./research tool temporary-branching`. See the [open questions](OPEN_QUESTIONS.md), [decision history](DECISIONS.md) and [research skills](AGENTS.md#research-workflow).

The [brain map](BRAIN.md) connects research on attention, memory, action and learning to the toolbox. It separates neuroscience findings from model analogies and open questions.

Our working hypotheses explore how [cortical columns](CORTICAL_COLUMNS.md) might compete, how [the thalamus](THALAMUS.md) might group and select signals, and how [imagery and inner speech](IMAGERY.md) could emerge as different systems learn to predict one another. [Local learning](LOCAL_LEARNING.md) asks what information each connection would need to make this work.

[Communication between Transformers](COMMUNICATION.md) proposes two ways to test what models can teach each other, through spoken questions and answers or through tokens whose meanings they learn together.

[Protecting weights and sharing Transformer layers](TRANSFORMER_PLANE.md) asks whether connections can learn to resist change and how parallel branches could read different parts of a common plane of activations.

[Learning from missing information and slower teachers](MASKED_PREDICTION.md) connects masked prediction, communication between models, memory over different timescales and competition by prediction error.

[Branching, local prediction and long memory](BRANCHING.md) connects a [small working example of dynamic programming](column/dev/README.md#neighboring-cells-and-dynamic-programming) with the motivation for [testing 20,000 tiny language experts](TOOLBOX.md#comparing-small-experts-at-a-fixed-active-width).

## ⚠️ Security Warning

**DO NOT commit API keys, credentials, tokens, or sensitive data to this repository.**

- Use environment variables or `.env` files (gitignored)
- Use credential managers or secret vaults
- Review your commits before pushing

## Topics

Current memory work uses the single available RTX 3090 on GPU 0.

State as of 2027-01-01. Each topic's README has its own progress table, one row per experiment.

| Topic | Question | Experiments | State |
|---|---|---|---|
| [visual-motor-agent](visual-motor-agent/README.md) | What does a small agent learn about its own actions from prediction alone? Can one universal next-token model see, predict and act, learning online in one life? | 488 (through vm-00489) | **Active** since 2026-10-23. The default agent eats 71.6 food and 8.3 poison per 1k ticks in its food world and returns .68 of the balls in Breakout after 60k ticks (vm-00108). Since 2026-11-26 the focus is prediction and memory in worlds the model watches. [vm-00489](visual-motor-agent/00489-cursor-index/README.md) (2026-12-29). A reversible patch index preserved every pixel. With paired flashes, mean storage fell from 12,499 to 3,845 bytes. |
| [thalamus-sorter](thalamus-sorter/README.md) | Can neurons be arranged so that correlated ones become neighbours, from their temporal signals alone? | 34 (through ts-00035) | [ts-00035](thalamus-sorter/00035-hard-motion/README.md) · Complete · Selecting the stronger match solved all clean trials. Refusal stopped 38 visible errors but declined 1,178 valid forecasts. |
| [column](column/README.md) | Can a small cell learn categories online with local Hebbian rules and no backprop (a cortical minicolumn model)? | 121 (through c/00121) | [c/00121](column/00121-selector-noise/README.md) · Complete · With 5% noisy answers a distribution over 24 visual mappings recovered stably by 24 in 1,104/1,104 cases. Restarting exact elimination found every map but held just 214 by 24. |
| [llm-fundamentals](llm-fundamentals/README.md) | Can a frozen reader use continuous memory? | 621 listed | [F00620](llm-fundamentals/00620-e5-geometry/README.md) · F619’s single-vector Transformer retained higher effective rank than averaging within all 500 LongMemEval histories at merge three. Its top choice agreed with averaging on 42.4% of queries over complete groups. |

The [reusable predictors plan](REUSABLE_PREDICTORS.md) connects the four topics. The [March 2026 routed prediction plan](RESEARCH_PLAN.md) records the original questions. Its phases have not been run as written. The [visual-motor architecture](visual-motor-agent/ARCHITECTURE.md) keeps its own plan in sections 13, 15 and 16, prioritizing world prediction and memory, then a state carried between ticks and many small predictors.

## Repository Structure

```
research/
├── README.md                          # This file
├── REUSABLE_PREDICTORS.md             # Current research goal, four priorities and where to resume
├── OPEN_QUESTIONS.md                  # Unresolved tests and proposed controls
├── DECISIONS.md                       # Evidence behind research choices and when to revisit them
├── AGENTS.md                          # Getting started and choosing a research skill
├── .agents/skills/                    # Research workflows
├── research                           # Read-only search command
├── research_tools/                    # Index builder, curated method details and checks
├── TOOLBOX.md                         # Techniques, evidence and open questions by problem
├── BRAIN.md                           # Brain circuits, learning mechanisms and model analogies
├── CORTICAL_COLUMNS.md                # Working hypothesis about competition, fatigue and recovery
├── THALAMUS.md                        # Working hypothesis about correlated activity and cortical feedback
├── IMAGERY.md                         # Working hypothesis about perception, imagery and inner speech
├── LOCAL_LEARNING.md                  # Working hypothesis about local plasticity, competition and reward
├── COMMUNICATION.md                   # Proposed tests of speech and learned messages between Transformers
├── TRANSFORMER_PLANE.md               # Weight protection and attention across layers and branches
├── MASKED_PREDICTION.md               # Missing tokens, slower teachers and competition by reconstruction error
├── BRANCHING.md                       # Neighboring cells, branch lifetimes and tiny language experts
├── CLAUDE.md                          # Guidance for Claude Code: state of the repository, conventions, doc upkeep
├── RESEARCH_PLAN.md                   # The routed-prediction plan (March 2026)
├── visual_motor_learning_*.md         # The starting plans of visual-motor-agent
├── topic-name/                        # Research topic (e.g., visual-motor-agent)
│   ├── README.md                      # Topic overview, current state, progress table
│   ├── CLAUDE.md                      # How to work in the topic
│   ├── dev/                           # Active development: code, configs, tests
│   ├── tasks/                         # Numbered task plans, written before implementing
│   └── 00001-experiment-name/         # Individual experiment
│       ├── README.md                  # Experiment report
│       ├── Makefile                   # Reproduces the experiment
│       └── images/                    # Small PNGs for the README (optional)
└── _templates/                        # Templates for new topics/experiments
```

Source code is not copied into experiment directories: the git tag of each experiment preserves it. Outputs (checkpoints, logs, videos) live in `~/data/research/<topic>/`, outside the repo.

## Topic README Template

Each research topic folder should have a README.md with:

1. **Objective** — What are we trying to achieve?
2. **Hypothesis** — What do we believe and why?
3. **Success Criteria** — How do we know if we succeeded?
4. **Background** — Relevant papers, prior work, context
5. **Setup** — Environment, dependencies, hardware requirements
6. **Progress** — Summary of experiments and findings, one table row per experiment
7. **Open Questions** — What we still don't know

An active topic also keeps a dated **Current state** section near the top.

## Experiment README Template

Each experiment folder (e.g., `00001-baseline-transformer`) should have a README.md with:

1. **Date** — When the experiment was conducted
2. **Goal** — What specific question does this experiment answer?
3. **Method** — What was the approach/setup?
4. **Configuration** — Key hyperparameters, settings
5. **Results** — What happened? Include metrics, plots
6. **Conclusions** — What did we learn?
7. **Next Steps** — What should follow from this?

## Experiment Naming Convention

```
NNNNN-short-descriptive-name
```

- `NNNNN` — 5-digit zero-padded sequential number (00001, 00002, ...)
- `short-descriptive-name` — Lowercase, hyphen-separated, concise

Examples:
- `00001-baseline-gpt2-small`
- `00002-linear-attention-test`
- `00003-thalamic-sorting-sim`

## Creating a New Topic

```bash
mkdir -p topic-name
cp _templates/TOPIC_README.md topic-name/README.md
# Edit the README with your topic details
```

Add the topic to the Topics table above and to the table in `CLAUDE.md`.

## Creating a New Experiment

```bash
cd topic-name
ls -d [0-9]* | sort -V | tail -1                 # the last number used; take the next one
mkdir NNNNN-experiment-name
cp ../_templates/EXPERIMENT_README.md NNNNN-experiment-name/README.md
cp ../_templates/EXPERIMENT_MAKEFILE NNNNN-experiment-name/Makefile
# Edit the README with your experiment details
```

The full workflow (plan, run, write up, tag) is [`llm-fundamentals/dev/EXPERIMENT_PROTOCOL.md`](llm-fundamentals/dev/EXPERIMENT_PROTOCOL.md). Add the experiment's row to the topic README's progress table when the directory is created, and complete it at the write-up.

## Git Workflow

1. Work on `master` and commit frequently with clear messages
2. When an experiment is written up, tag its final state and push the tag: `exp/NNNNN` (llm-fundamentals), `exp/vm-NNNNN`, `exp/ts-NNNNN`, `c/NNNNN`
3. A last commit marks the experiment complete with its source tag

## Large Files

Checkpoints, logs, videos and datasets stay out of the repo, in `~/data/research/<topic>/exp_NNNNN/`.

- Experiment READMEs quote the key numbers, not full logs
- Small PNGs for a README go in the experiment's `images/` folder (at most 960 px wide and 200 KB each)

---

*"It's not about pre-programming every detail – it's about designing systems that can learn to wire themselves."*
