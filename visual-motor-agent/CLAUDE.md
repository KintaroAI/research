# Visual–Motor Agent

How to work in this topic. Every session that touches the topic reads this file, so it holds only what every session
needs. The detail on any one tool, option or experiment is in `notes/` (the table below). Keep it short: the rule is
at the end.

## What the topic is

One **universal model** living **one life**: a causal Transformer in which every token (image patch, body value, move)
predicts the next one through the same head and loss, learning online from its own replayed experience. The model is
C++/CUDA, the worlds are Python, and since vm-00134 several small PyTorch models stand beside it for ideas that are
quicker to try there. The topic began on 2026-10-23 as a click task (a small agent learns to move a cursor and click
a red circle from pixels only: vm-00001 to vm-00018, plan `../visual_motor_learning_plan.md`).

Read first:

- **`README.md`, section Current state:** the default agent, the reference numbers, the known limits, what is running.
  Its Progress table has one row per experiment.
- **`ARCHITECTURE.md`:** the design and the plans. Section 13 is the research plan, section 15 the world model first
  and its measures, section 16 the plan of 2026-12-12 (a state carried between ticks, then many small predictors).
  `ARCHITECTURE_REVIEW.md` is the model as built, with every parameter and buffer.
- **An experiment's report** is its own `NNNNN-name/README.md`; its `Makefile` reproduces it and is the reference for
  that model's command lines.

## The owner's standing decisions

- **The world model first, and watching first** (2026-11-26). Prediction, dream and memory are improved before anything
  else, for now without the model's own moves or decisions: it watches worlds that move by themselves.
- **Two models are compared by measures that do not depend on their parts** (`dev/wm_measures.py`), never by the loss.
- **The universal model has priority:** no handling special to one kind of input or one world; a fix must hold for all
  worlds.
- **Few seeds first** (2026-11-27: "I do not need scientific and statistically significant results - just either it's
  working or not - we will be running multiple seeds as soon as we find something meaningful to run it about"). A new
  idea gets 1 to 2 seeds an arm and the fewest arms that say whether it works; call the result a look, not a
  measurement. More seeds only for something worth confirming, and ask first. Experiments before that date ran 6 to 12
  seeds an arm: do not copy that from their Makefiles.
- **One tick is about 1 ms of virtual time** (2026-11-30). The model should come to predict about 100 ticks ahead, so
  things in the worlds should move far slower per tick. The slowing is a dial (`env.slow`), not a jump. Movement
  vectors as an input are the owner's idea for later: only when the owner asks.
- **Nothing new starts without the owner's word:** no new experiment (new lives or arms), no more seeds, no change of a
  plan on interim results. Proposals go into the report's section Next.
- **No lead or finding goes to the owner before the report has had its independent reading.**
- **Commit, tag and push each finished experiment** (owner, 2026-12-15). Include the model code and verify it against
  the run. Other commits, tags and pushes need the owner's word. No `Co-Authored-By` lines.
- **The exam's final set (seed 2001) stays unopened.** The spare seeds 3001, 3002 and 3003 are for looks.
- vm-00115's seeds 7 to 12 and its frozen tests were cancelled by the owner: do not run them.

## Where things are

- **`dev/`**: all code (work here). `dev/README.md`; `dev/ANALYSIS.md` (how to run lives and frozen tests of the
  universal model, its tables and videos).
  - **The universal model:** `src/vm_agent.cpp` (CPU; `libvmagent.so`, wrapped by `agent_lib.py`), `src/vm_cuda.cu`
    (GPU; `libvmcuda.so`, wrapped by `cuda_lib.py`), `lifetime.py` (one life), `world/` (the worlds),
    `reference/torch_reference.py` (the PyTorch reference of the gradient tests).
  - **Configs** (`configs/`): `U_agent.json` is the default agent (vm-00101's TT, since 2026-11-22). `W_discs.json` and
    `W_breakout.json` are the watched worlds (moving discs; the Breakout court played by a script); `W1_discs.json` and
    `W1_breakout.json` are the same with one transformer on the whole frame, the watching model since vm-00120.
    `--set env.renew=500` gives the disc world variety: one disc replaced every 500 ticks (vm-00153, `notes/variety.md`).
  - **The measures:** `wm_measures.py` (the exam of worlds no life has seen: next-frame skill, what a dream holds and
    for how long, the parts `course` and `drift`), `wm_curves.py` (a life's numbers by its ticks), `pred_show.py`.
  - **PyTorch models beside the universal one:** `latent_wm.py` (a transformer on frame codes), `dream_cnn.py` (a CNN
    on pixels), `both_ways.py` (one net run both ways), `x_net.py` (a frame and a movement image through one shared
    layer), `state_net.py` (that layer carried from tick to tick) with `twins.py` (matched pairs of stretches).
  - **`tests/`**: pytest files, one or more per module.
- **`notes/`**: the reference, by line of work (next section).
- **`tasks/NNNNN-name.md`**: numbered plans. Write one before implementing.
- **`NNNNN-experiment-name/`**: one directory per experiment, holding only `README.md`, `Makefile` and `images/` (small
  PNGs, at most 960 px wide and 200 KB each, made by `dev/readme_images.py`). No source copies and no other binaries:
  the git tag `exp/vm-NNNNN` preserves the source.
- **Outputs:** `~/data/research/visual-motor-agent/exp_NNNNN/`, never in the repo. READMEs quote key numbers only.
  `dev/output_name.py` picks the next run number for the older tools (`exp_NNNNN/RRR_name_sS/`).

## The notes

Each file holds, per experiment or tool: the options, the tools, the result and the pitfalls. They are large. Find the
entry (`grep -n 'vm-00150\|--move_img' notes/*.md`, or the Contents list at each file's top) and read only that part.

| File | What it holds |
|---|---|
| `notes/agent.md` | The files of `dev/` for the agent, and every option of the worlds and of a life up to vm-00118: the label, the worlds (`env.*`), attention in regions, Breakout, the learned baselines (DreamerV3, PPO), the acting rule |
| `notes/universal-model.md` | `model.universal` and its options: the instinct, the lookahead, self-forcing, memory, the text world; `lifetime.py`; the CUDA code |
| `notes/watching.md` | vm-00119 to vm-00133: the watched worlds, `wm_measures.py` (parts, decodings, exam sets), one transformer, self-forcing (vm-00121, vm-00139), `online.mix`, dice, and the lives that never see (`online.blind`, `online.clock`, `online.fast`, `online.tok`) |
| `notes/codes-cnn-slow.md` | vm-00134 to vm-00145: `latent_wm.py` (`--levels`, `--soft`, `--ahead`), the part `drift`, `dream_cnn.py`, `env.slow` and the slowed lives |
| `notes/masks-movement-state.md` | vm-00146 to vm-00152: `model.attn_tube`, `latent_wm.py --move`, `both_ways.py`, `dream_cnn.py --move_img`, `x_net.py`, `state_net.py`, `twins.py` |
| `notes/blocks.md` | vm-00154 on: `latent_wm.py --block` (a block of future frames in one pass), `--wide`, `--noise` and `score --passes`, `--echo`; a model's own zero (the repainted last frame); vm-00155: the block against SD at equal time, the cost of a tick alone and with the card full |
| [Forecasts on Discs and Breakout](notes/forecast-worlds.md) | Matched comparisons of forecast models in vm-00161 through vm-00179, including the runs trained on both worlds |
| [Vision compatibility](notes/vision-compatibility.md) | Frozen predictor, updated encoder or decoder, and paired reconstruction controls and vision selection from vm-00482 through vm-00485 |
| [Cortical competition and routing](notes/cortical-routing.md) | Evidence, local signatures, sparse feedforward experts and learning in a changing world (vm-00206) |
| [Ordered context and feedback](notes/ordered-context.md) | Evidence, recurrent state, competing readouts, interrupted streams and switching under misleading feedback from vm-00264 through vm-00417 |
| [Cursor game](notes/cursor-game.md) | Long training at different widths and learning from predicted moves, from vm-00418 onward |
| [Cursor experiments to repeat](notes/cursor-repeat-plan.md) | Cursor-only studies vm-00417 to vm-00436 with recommendations for a new encoder and decoder |
| `notes/variety.md` | vm-00153 on: the watched disc world with variety (`env.renew`: a disc replaced now and then), how an exam and a home set are made for it, the tools of `exp_00153/scratch/` |
| `notes/design-decisions.md` | Why the C++/CUDA agent is built as it is, the checkpoint header, what the CPU change of 2026-12-08 means for the build, the MuJoCo source build |
| `notes/focus-log.md` | One paragraph per experiment from vm-00117 to vm-00152: the owner's words, what was run and found, what was proposed next. A record; new experiments do not add to it |

## Build, test, run (from `dev/`)

```bash
make setup          # venv: numpy, pillow, matplotlib, pytest, CPU torch (torch: tests only)
make                # libvmagent.so
make test           # C++ unit tests (GEMM, acting == training bitwise, determinism, checkpoints)
make pytest         # world/reward/leak tests, JS equivalence, PyTorch gradient equivalence
make bench          # acting / update throughput
make libvmcuda.so   # the GPU update (nvcc, cuBLAS); tests/test_cuda_model.py skips without it
./venv/bin/python -m pytest tests/test_state_net.py -q      # one test file, no GPU needed
```

Two Pythons: `dev/venv/bin/python` (CPU torch; the universal model reaches the card through its own libraries) and
`~/venvs/vm-gpu/bin/python` (CUDA PyTorch, for the PyTorch models). Do not `pip install mujoco` (a source build:
`notes/design-decisions.md`).

```bash
# a life of the watching universal model, then its exam at one checkpoint
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 ./venv/bin/python lifetime.py --config configs/W1_discs.json \
    --seed 1 --set name=ARM --set online.steps=60000
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 ./venv/bin/python wm_measures.py score RUN_DIR --step 60000 --decode pair

# the first agent's PPO loop and its tools (vm-00001 to vm-00018)
./venv/bin/python train.py --config configs/A_baseline.json --seed 1 --total-steps 1000000 --set train.threads=64
./venv/bin/python analyze_dynamics.py RUN_DIR --ckpt ckpt_final.bin
./venv/bin/python plot_runs.py RUN1 RUN2 -o curves.png --labels A C
```

For any other command line, copy from the newest Makefile of that model: vm-00145 (the universal model watching),
vm-00148 (`latent_wm.py`), vm-00149 (`both_ways.py`), vm-00150 (`dream_cnn.py`), vm-00151 (`x_net.py`), vm-00152
(`state_net.py`, `twins.py`), vm-00153 (the universal model and `dream_cnn.py` in the world with variety), vm-00154 (`latent_wm.py` with a block of frames).

## The machine and long jobs

- **GPU availability.** As of 2026-12-24 the RTX 3090 is the only available GPU. Use
  `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`. The RTX 4090 is offline. Some old Makefiles
  default to `CARD=1`. Check the original hardware requirements before trying to reproduce an older run.
- **The owner runs llama.cpp (`llama-server`) on this machine.** Leave its processes and files alone. Look at the load
  and at `nvidia-smi` before any timing, and time a GPU change alone on its card. A cost of a tick is not one number:
  a PyTorch life alone on a card can be held back by one CPU core with the card mostly idle, so time it with the card
  full as well (vm-00155: `exp_00155/scratch/full.sh`, `util.sh`).
- **At most four scoring processes a card,** fewer beside lives. Limit them by count, never by reading the card's
  memory. Of the universal model with windows of 64 (`--chunk 64`) at most two: one holds about 7.7 GB, and four
  ran both cards out of memory (vm-00153).
- **MPS** is not running and the PyTorch lives do not need it. Ask the owner before starting or restarting the daemon.
- **A long job runs detached and ends by writing a marker file**
  (`setsid nohup sh SCRIPT > /dev/null 2>&1 < /dev/null &`); wait for it with one background waiter per marker
  (`until [ -e MARKER ]; do sleep 20; done`).
- **Never `pkill -f`:** the pattern matches the calling shell too. Kill by PID. Never judge a job dead through
  `ps ... | grep PATTERN | grep -v grep` (it hides every process whose command line contains `grep`, and a waiting
  queue job does): use the PID or a bracket pattern (`grep "[l]ifetime.py"`). Never wait with `pgrep -f` on a pattern
  the waiter's own shell carries. Stop an old job before starting its replacement (on 2026-11-26 a job taken for dead
  started the same six lives into the same folders as its replacement).
- **Running lives read the code as it is when each process starts.** While lives or queues run, change scoring code in
  a copy or wait; keep the file the lives ran in `exp_NNNNN/src/`.
- **The outputs are on the owner's NAS** (`~/data/research` is a symlink to an NFS mount) and the link is slow: about
  12 MB/s writing, 5 MB/s reading, milliseconds per file operation. Scratch work with many small files goes on the local
  disk (`/tmp`, `/dev/shm`). `sed -i` there complains about permissions but the edit is made. Reach the NAS only
  through the mount: no logins, no credentials.
- **Never edit a checkpoint in place** (copies only). No large logs or videos in the repo.
- **`.gitignore` has `**/*token*`,** a security rule that is not to be changed without the owner's word. A file with
  "token" in its name needs `git add -f`.

## Reading results: what the independent readings keep finding

Each of these changed a report's headline at least once. The experiment named has the detail.

- **Two runs of one life differ by more than most small gains** (up to .08 in the share of food discs held at dreamed
  tick 8, vm-00136). A difference is a finding only against what two runs differ by. Two runs of one seed of
  `dream_cnn.py` are near-copies: use a second seed (vm-00150).
- **One checkpoint is a sample** (this CNN swings by up to 4 dreamed ticks between checkpoints, vm-00142). Read the six
  checkpoints of the second half, and give the by-checkpoint row beside any lead. And a mean over checkpoints
  can hide a net that refits to what it has at each: where the world changes between checkpoints, read each against
  what the life has then (vm-00153).
- **A life's level on the disc exam is set in good part by its own two disc sizes** (vm-00145). Split the exam by disc
  size before reading a difference between seeds.
- **"Held within 2 px" forgives a disc repainted too large and does not see a disc that is gone.** Read the centre rule
  and the painted area beside it (`twins.centre`; vm-00145, vm-00152) and the share not found at all (vm-00146).
- **A measure must be shown to have its zero and its one for every arm** (vm-00151). A model's zero is its own repainted
  last frame, not the raw one: a pilot read "against copying" passed a block that had learnt nothing (vm-00154). An arm that reads a zero by
  construction has no reading there: give the baseline the fair form of the test before saying what a new part adds
  (vm-00152).
- **A rule read at a floor or a ceiling sees nothing** (vm-00147, vm-00151). Check the number beforehand; set the rule
  in the plan before any life, and ask both seeds.
- **A verdict over the yardstick by under .01 is a near tie:** test it with a second throw of the dice, the spare
  exams and a checkpoint left out (vm-00148).
- **Name the decoding.** `pair` for the universal model's exam, dice for a long dream (vm-00125); a rounded code's
  dream stalls with `mode` in a slowed world and not with `draw` (vm-00147).
- **A net that learns from its memory knows its own life by heart** (vm-00151). Read it on worlds it has not lived.
- **A wider token needs a control of the same width** (vm-00147), and the control is read on every number (vm-00148).
- **A yardstick without a net may see only what a frame shows** (vm-00152). In the court, copying the last frame pays
  for the ball twice (vm-00149).
- **A mechanism seen in one case is not the cause of another,** and "why is not known" unless tested (vm-00146,
  vm-00149).
- **Read past what the lives learnt from:** a longer hiding, a longer dream, a size not seen (vm-00152).
- **Run wrong versions of the code against the tests** (vm-00151: twelve passed), and count before writing "exactly",
  "in every cell" or "on any number".
- **A pilot's short lives are read over their whole length:** a collapsed life looks like "not alive yet" if it is
  ranked by its last stretch (vm-00149).

## Reporting and docs

- **Plan first:** a numbered plan in `tasks/`, with the readings (what counts as "works") set before any life.
- **Two independent readings:** of the code beside the lives, and of the report before anything goes to the owner.
  Count each finding again with the project's scoring. New readings made after a reader's report go into files with
  names of their own; the files the reader verified stay as they are. Say what was not read again.
- **To the owner:** the answer first, short, in plain words. A world-model result comes with a video
  (`exp_NNNNN/videos/`).
- **The write-up** (the rule is the root `CLAUDE.md`, section Keeping the docs current). Experiment READMEs are
  technical reports (hypothesis, method, results, analysis).
  1. The experiment's `README.md`, `Makefile` and `images/`.
  2. Its row in the Progress table of `README.md` (a new directory gets its row at once, with the status Planned or
     Running; the write-up completes it: a few sentences and the headline numbers), and the section Current state
     where the result changes it.
  3. Its entry in the notes file of its line of work: options, tools, the result in short, pitfalls.
  4. A line in this file only if every session needs it.
  5. The root tables.
  6. Before completion or tagging, follow the [completion checklist](../AGENTS.md#complete-a-research-iteration).

  Check that no row is missing: `ls -d [0-9]*/ | wc -l` and `grep -c '^| \[\?0' README.md` must be equal.
- **After each experiment finishes:** commit the report, task, Makefile, figures, model and evaluation code, tests
  and documentation ("... written up (Complete, pending tag)"). Tag that commit `exp/vm-NNNNN`. Verify the tagged
  model, config and scripts against the run and check the reproduction commands from a clean checkout. Set the
  report's source line and commit "Mark experiment complete (source: exp/vm-NNNNN)". Push the branch and the new
  tag, then verify both remote references. Keep checkpoints, logs and videos in the data folder.
- No literal pipe characters inside markdown table cells (write words or `abs(d)`).

## Keeping this file short

This file was 324 KB on 2026-12-13, most of it one entry per experiment, and was cut to what every session needs.
Keep it under about 250 lines. An experiment adds to its notes file, to `README.md` and to its own report, not here.
A line is added here only for a new standing decision of the owner, a new file or model in "Where things are", a change
of the machine, or a lesson that has come up in more than one experiment. If the notes file of a line of work passes
about 120 KB, start a new one and add its row to the table above.
