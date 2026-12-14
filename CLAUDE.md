# CLAUDE.md

Guidance for Claude Code in this repository. This file is loaded into every session, so it is kept short: what is common to all topics and the state of the whole repository. The rule that keeps it short is in "Keeping the docs current".

## Project overview

Research repository for AGI development (KintaroAI): small hands-on experiments on how a system can learn to predict, remember and act, from GPT-2 in raw CUDA to self-organizing maps and an agent that learns online from pixels.

There are four topics. Each is a directory with its own `README.md` (overview, current state, progress table), its own `CLAUDE.md` (how to work in it: read it before working there), numbered experiments, `tasks/` and `dev/`.

### Topics and state (2026-12-14)

| Topic | What it is | State | Latest experiment |
|---|---|---|---|
| `visual-motor-agent/` | One universal next-token model (pixels, body, moves) living one life and learning online; C++/CUDA model, Python worlds, small PyTorch models beside it | **Active** since 2026-10-23 | vm-00154 (2026-12-14): many frames at once. A frame-code transformer taught to paint 8 frames in one pass dreams far better than the plain one, but the gain is from being taught on later ticks; against the model taught on its own dreamed steps it is behind at equal ticks and ahead at equal time |
| `thalamus-sorter/` | Topographic maps from temporal correlation; clusters wired to columns, a feedback loop, a forage benchmark | Parked | ts-00028 (2026-11-14); before it ts-00027 (April) |
| `column/` | A soft winner-take-all cell with Hebbian learning and no backprop (a cortical minicolumn model) | Parked since 2026-03-18 | 00016 |
| `llm-fundamentals/` | GPT-2 training in raw CUDA/C: banded sparsity, grokking, sequential evaluation, fact memorization | Parked since 2026-11-12 | 00021 |

### Current focus (2026-12-14)

All current work is in `visual-motor-agent/`. Its `CLAUDE.md` has the owner's standing decisions, where things are, and the rules for running, reading and reporting.

- **The world model first, and watching first** (the owner, 2026-11-26). Prediction, dream and memory are improved before anything else, for now without the model's own moves or decisions: it watches worlds that move by themselves (moving discs; the Breakout court played by a script). Two models are compared by measures that do not depend on their parts, never by the loss (`visual-motor-agent/dev/wm_measures.py`; `visual-motor-agent/ARCHITECTURE.md` section 15).
- **The plan being followed** is `visual-motor-agent/ARCHITECTURE.md` section 16 (2026-12-12): a state carried between ticks first, then many small predictors. Its first experiment is vm-00152; vm-00153 (variety in the watched world) and vm-00154 (many frames at once) were put before its next step.
- **The latest result** (vm-00154, the owner's idea): the frame-code transformer (`dev/latent_wm.py --block 8`) paints the next 8 frames in one pass. It dreams far better than the same model painting one frame at a time, because it is taught on later ticks; the model taught on its own dreamed steps is ahead of it at equal ticks and behind it at equal time. Blank future frames are not needed (`--echo 1`), and the cleaning passes of a video model did not help. The report is `visual-motor-agent/00154-frames-at-once/README.md`; its section Next lists the proposals. Before it, vm-00153: the watched disc world with variety (`env.renew`), in which the universal transformer stops painting its own discs' size onto new discs. `visual-motor-agent/tasks/00167-an-eye-that-moves.md` is a plan (not started) for moves as an input without decisions.
- **What comes next is the owner's to choose.** Nothing new starts without the owner's word.
- **The default agent** of `visual-motor-agent` is `dev/configs/U_agent.json` (vm-00101's TT, since 2026-11-22). Experiments in the food worlds start from it. Where it stands, its reference numbers and known limits: `visual-motor-agent/README.md`, section Current state.
- **The history, one paragraph per experiment since 2026-11-26:** `visual-motor-agent/notes/focus-log.md`. One row per experiment: the Progress table of `visual-motor-agent/README.md`.
- **Hardware:** a QEMU VM with 128 vCPUs (an AMD EPYC 7702P passed through; AVX, AVX2 and FMA since 2026-12-08, no AVX-512), 251 GB RAM, and two cards: an RTX 3090 (GPU 0) and an RTX 4090 (GPU 1), in that order only under `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The RTX 4090 is about 1.5 times faster.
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

- Commit, tag and push only on the owner's word; no co-authored-by lines in commit messages
- Few seeds first (the owner, 2026-11-27): a new idea is tried on 1 to 2 seeds an arm to see whether it works at all; runs of many seeds wait until something is worth confirming, and for the owner's word (`visual-motor-agent/CLAUDE.md`, the owner's standing decisions)
- No CI/CD or linting — pure research workflow
- Experiment READMEs serve as technical reports (hypothesis, method, results, analysis)
- Write a numbered task plan in the topic's `tasks/` before implementing
- Experiment outputs, checkpoints and logs go to `~/data/research/<topic>/`, never into the repo; READMEs quote key numbers only
- `llm-fundamentals` build notes (`nvcc` with flags `-O3 -lcublas -lm`, the test suites, the checkpoint format) are in `llm-fundamentals/CLAUDE.md`
