# CLAUDE.md

Guidance for Claude Code in this repository. This file is loaded into every session, so it is kept short: what is common to all topics and the state of the whole repository. The rule that keeps it short is in "Keeping the docs current".

## Project overview

Research repository for AGI development (KintaroAI): small hands-on experiments on how a system can learn to predict, remember and act, from GPT-2 in raw CUDA to self-organizing maps and an agent that learns online from pixels.

There are four topics. Each is a directory with its own `README.md` (overview, current state, progress table), its own `CLAUDE.md` (how to work in it: read it before working there), numbered experiments, `tasks/` and `dev/`.

### Topics and state (2027-01-01)

| Topic | What it is | State | Latest experiment |
|---|---|---|---|
| `visual-motor-agent/` | One universal next-token model (pixels, body, moves) living one life and learning online; C++/CUDA model, Python worlds, small PyTorch models beside it | **Active** since 2026-10-23 | vm-00489 (2026-12-29). Index exact patch changes to answer sparse questions about either the command or the flash after recording. |
| `thalamus-sorter/` | Topographic maps from temporal correlation; clusters wired to columns, a feedback loop, a forage benchmark | Complete · 2026-12-27 | 34 through ts-00035. Selecting the stronger match solved all clean trials. Refusal stopped 38 visible errors but declined 1,178 valid forecasts. |
| `column/` | A soft winner-take-all cell with Hebbian learning and no backprop (a cortical minicolumn model) | Complete · 2026-12-29 | 121 through c/00121. With 5% noisy answers a distribution over 24 visual mappings recovered stably by 24 in 1,104/1,104 cases. Restarting exact elimination found every map but held just 214 by 24. |
| `llm-fundamentals/` | CUDA/C training, PyTorch and frozen language model memory | Active · 2027-01-01 | 611 listed. F00610. With a supplied book, the reader recovered the story, person and updated city on 339/384 paired returns. Global search solved 115. |

### Current focus (2027-01-01)

The [reusable predictors plan](REUSABLE_PREDICTORS.md#where-to-resume) tracks ongoing work on specialization and access.

- **Text memory** · [Continuous memory](CONTINUOUS_MEMORY.md) · [F610](llm-fundamentals/00610-memory-pickup/README.md) Reopening four originals kept 339/345 of the full-list wins at 60.69% of ranking inputs. With the same per-question ceiling, reading in lexical order solved 327. On fresh interruptions test whether asking for a longer cue or checking a fifth original near a close decision improves supported answers. Freeze each rule separately and match its extra requests and input cost against scheduled and random checks. Include absent and wrong books, paraphrases and convincing lexical decoys.

The visual experiments are in `visual-motor-agent/`. Its `CLAUDE.md` has the owner's standing decisions, where things are, and the rules for running, reading and reporting.

- **The world model first, and watching first** (the owner, 2026-11-26). Prediction, dream and memory are improved before anything else, for now without the model's own moves or decisions: it watches worlds that move by themselves (moving discs; the Breakout court played by a script). Two models are compared by measures that do not depend on their parts, never by the loss (`visual-motor-agent/dev/wm_measures.py`; `visual-motor-agent/ARCHITECTURE.md` section 15).
- **The plan being followed** is `visual-motor-agent/ARCHITECTURE.md` section 16. The carried state was first tried in vm-00152 and revisited with video clips in vm-00168 and vm-00178.
- [vm-00489](visual-motor-agent/00489-cursor-index/README.md) (2026-12-29). A reversible patch index preserved every pixel. With paired flashes, mean storage fell from 12,499 to 3,845 bytes.
- **Forecasts.** The [comparisons](visual-motor-agent/notes/forecast-worlds.md) cover vm-00161 through vm-00179 and the follow-ups approved 2026-12-16, vm-00180 through vm-00189. All ten follow-ups are complete.
- **The default agent** of `visual-motor-agent` is `dev/configs/U_agent.json` (vm-00101's TT, since 2026-11-22). Experiments in the food worlds start from it. Where it stands, its reference numbers and known limits: `visual-motor-agent/README.md`, section Current state.
- **History.** The Progress table in `visual-motor-agent/README.md` covers every experiment. The older `visual-motor-agent/notes/focus-log.md` covers vm-00117 through vm-00152.
- **Hardware.** The QEMU VM has 128 vCPUs (AMD EPYC 7702P with AVX, AVX2 and FMA), 251 GB RAM and one available GPU as of 2026-12-31. Use GPU 0, the RTX 3090 with 24 GB.
- **Where the outputs live** (the owner, 2026-12-04): `~/data/research` is a symlink to `/data/research`, a folder of the owner's Synology NAS mounted over NFS (about 16T free). The link is slow (about 12 MB/s writing and 5 MB/s reading; a file operation costs milliseconds, so listing a folder of a thousand files takes seconds): put scratch work that makes many small files on the local disk (`/tmp`, `/dev/shm`). It is a hard mount: a job that touches the folder while the NAS is down waits until it is back. Files there belong to the NAS's admin account whoever writes them.

## Repository structure

- **`<topic>/README.md`** — the topic's overview, current state and Progress table (one row per experiment)
- **`<topic>/CLAUDE.md`** — how to work in the topic: build, run, rules, and where its reference notes are
- **`<topic>/dev/`** — active development directory (work here)
- **`<topic>/tasks/NNNNN-name.md`** — task plans, written before implementing
- **`<topic>/NNNNN-experiment-name/`** — one directory per experiment: `README.md` (the technical report), `Makefile` (reproduces it) and, where used, `images/` with small PNGs for the README. No copies of the source: the git tag preserves it (`exp/NNNNN` for `llm-fundamentals`, `exp/vm-NNNNN`, `exp/ts-NNNNN`, `c/NNNNN`). Some early experiments also hold scripts.
- **`visual-motor-agent/notes/`** — that topic's reference by line of work: options, tools, results and pitfalls of every experiment. Large files: find the entry and read only that part
- **`_templates/`** — README and Makefile templates for experiments and topics
- **`RESEARCH_PLAN.md`** — the routed-prediction plan of March 2026 (thalamocortical modules against recurrent baselines); its phases have not been run as written. Its questions are taken up again, in another order, by the plan of 2026-12-12 in `visual-motor-agent/ARCHITECTURE.md` section 16
- **`visual_motor_learning_plan.md`**, **`visual_motor_learning_transformer.md`** — the starting plans of `visual-motor-agent`; its current design and research plan are in `visual-motor-agent/ARCHITECTURE.md`

Experiments follow the naming convention `NNNNN-short-descriptive-name` (5-digit zero-padded sequential, per topic). The workflow (plan, run, write up, tag) is `llm-fundamentals/dev/EXPERIMENT_PROTOCOL.md`; `column/EXPERIMENT_PROTOCOL.md` is that topic's copy.

## Keeping the docs current

Before completing or tagging each iteration, follow the shared
[completion checklist](AGENTS.md#complete-a-research-iteration). It covers the toolbox,
research tools, compact lessons and evidence checks for every topic and outcome.

The READMEs, the notes and the CLAUDE.md files are part of the work. On 2026-11-25 the `visual-motor-agent` table was 45 experiments behind and this file described one topic of four. Update them in the same change as the work, without being asked:

1. **A new experiment directory** (planned or running): add its row to the topic README's Progress table, with the status Planned or Running and what is being run.
2. **A write-up:** complete the row: what was run (arms, seeds, ticks), the status, and the key result in a few sentences with its headline numbers, taken from the experiment README's conclusions. One row per experiment directory, in order. The experiment's README has the rest.
3. **The topic README's "Current state" section:** revise it when a write-up changes what it says: the default agent or config, the reference numbers, a limit found or lifted, what is running. Put the new date in its heading.
4. **The topic's notes** (`visual-motor-agent/notes/`; in the other topics the topic `CLAUDE.md`): every new option, tool, config, default or pitfall, in the file of its line of work. The topic `CLAUDE.md` gets a line only for what every session in the topic needs.
5. **This file and the root `README.md`:** the topic table (state, latest experiment) and "Current focus", whenever a topic's latest experiment, its state (active, parked), the default agent or the hardware changes. The two tables carry the same facts: change them together, with the date.

Rules for all of them:

- **The two files every session loads stay short.** This file was 197 KB and `visual-motor-agent/CLAUDE.md` 324 KB on 2026-12-13, nearly all of it one long paragraph per experiment; both were cut and the paragraphs moved to `visual-motor-agent/notes/`. Keep this file under about 100 lines and 15 KB, and the topic file under about 250 lines and 30 KB (`wc -c CLAUDE.md visual-motor-agent/CLAUDE.md`). In this file the latest experiment gets at most two sentences in the table and one bullet in Current focus, and the bullet of the experiment before it is taken out. Nothing is copied here that a report, a README row or a notes file already says: point to it.
- Take numbers from the experiment's own README, never from memory. Interim numbers of running jobs stay out.
- No literal pipe characters inside table cells (write words or `abs(d)`).
- Before finishing a write-up, check that no row is missing. The two counts must be equal:
  ```bash
  ls -d visual-motor-agent/[0-9]*/ | wc -l; grep -c '^| \[\?0' visual-motor-agent/README.md
  ```
- If you find these files behind the repository (an experiment without a row, a stale date or state), fix that first and say so.

## Conventions

- The owner authorized committing, tagging and pushing each finished experiment on 2026-12-15. Verify that each tag includes the model and reproduction code. See the topic's reporting procedure. Other commits, tags and pushes still need approval. No co-authored-by lines in commit messages.
- Few seeds first (the owner, 2026-11-27): a new idea is tried on 1 to 2 seeds an arm to see whether it works at all; runs of many seeds wait until something is worth confirming, and for the owner's word (`visual-motor-agent/CLAUDE.md`, the owner's standing decisions)
- No CI/CD or linting — pure research workflow
- Experiment READMEs serve as technical reports (hypothesis, method, results, analysis)
- Write a numbered task plan in the topic's `tasks/` before implementing
- Experiment outputs, checkpoints and logs go to `~/data/research/<topic>/`, never into the repo; READMEs quote key numbers only
- `llm-fundamentals` build notes (`nvcc` with flags `-O3 -lcublas -lm`, the test suites, the checkpoint format) are in `llm-fundamentals/CLAUDE.md`
