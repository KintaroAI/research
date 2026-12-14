# Design decisions of the C++/CUDA agent, the cards, and the MuJoCo build

Why the agent is built as it is (the CPU agent and its GPU update, information hygiene, context blocks, verified gradients, the checkpoint header, what a CPU change means for the build) and how MuJoCo was built on this machine.

Moved word for word from `visual-motor-agent/CLAUDE.md` on 2026-12-13 (sections Key Design Decisions and Build & Test).

## Key design decisions

- **The agent runs on the CPU** (QEMU VM, 128 vCPUs, SSE4.2 only): C++17 with OpenMP and a hand-written
  SSE GEMM. Since 2026-10-24 the VM also has an RTX 3090 (24 GB, sm_86, driver 595, nvcc 12.0), and since
  2026-10-25 an RTX 4090 (24 GB, sm_89). `libvmcuda.so` carries native code for both.
  - **Pick a GPU with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N`.** CUDA numbers devices fastest-first by
    default, so without the order variable `CUDA_VISIBLE_DEVICES=0` is the 4090, while `nvidia-smi`'s GPU 0 is the
    3090. The 4090 is about 1.5× faster (8×8-patch update with the act token 3.8 ms against 5.6); three 8×8-patch lifetimes per card at
    once run at 113 ticks/s each on the 4090 and 74 on the 3090. One MPS daemon serves both cards.
  - **Two cards again since 2026-12-12** (the owner took the RTX 4090 out on 2026-12-10 and put it back on 2026-12-12):
    GPU 0 the RTX 3090 and GPU 1 the RTX 4090 under `CUDA_DEVICE_ORDER=PCI_BUS_ID`. vm-00150 and vm-00151 ran on the
    RTX 3090 alone and their Makefiles default to it (`CARD ?= 0`); the Makefiles with `CARD ?= 1` (vm-00140 to
    vm-00143, vm-00147 to vm-00149) run as written again. Count the scoring processes on a card (at most four on the
    RTX 3090), fewer beside lives. Costs quoted for the RTX 4090 are about 1.5 times faster than the RTX 3090 gives.
    A reboot ends the MPS daemon; it is not needed for the PyTorch lives.
  - **Profiling:** Nsight Compute works for this user (`NVreg_RestrictProfilingToAdminUsers=0` in
    `/etc/modprobe.d/nvidia-profiling.conf`): `ncu --metrics gpu__time_duration.sum --csv ./venv/bin/python SCRIPT`.
  - **The basic agent's lifetime can run on it** (tasks 00011, 00012): `src/vm_cuda.cu` → `make libvmcuda.so`,
    wrapped by `cuda_lib.py`; `online.py --set online.device=cuda`. Forward passes and updates run on the GPU;
    the weights come back to the C++ agent only for checkpoints. The update takes 1.8 ms against 31 ms in C++,
    and the online loop runs 202 steps/s against 24 (a 50k lifetime in 6 minutes). It supports the CNN model
    with coord, residual frames and U-Net skips; the frame, drives, move, inverse-dynamics and latent-dynamics
    losses, the planner's `encode`/`imagine`/`decode`, and patch tokens (tasks 00013, 00015): DMI, the planner
    agent L and vm-00010's patch-token agents run there. Windows longer than 32 tokens (patch tokens: `model.patch=8`
    gives 536 per window) use batched cuBLAS attention, any length (task 00018). Not PPO (only `train.py` uses it). GPU lifetimes are not
    bitwise reproducible against CPU ones, nor run to run (compare arms over seeds; frozen tests repeat exactly). `online.py --eval RUN --eval-device cuda` runs the frozen tests'
    forward passes on the GPU (about 10 s per checkpoint).
  - **Many lifetimes on one GPU: start the CUDA multi-process service** (`nvidia-cuda-mps-control -d`, with
    `CUDA_MPS_PIPE_DIRECTORY` set the same for the daemon and the runs). Twelve basic-agent lifetimes then run at
    69 steps/s each instead of 20.
  - **Keep it equivalent:** `tests/test_cuda_model.py` checks the loss and every gradient against
    `vm_debug_grads` (about 1e-7) and the forward against `vm_forward`. Re-run it after touching either side. The same parameter layout is shared,
    so the CUDA code's `ParamId` order must follow `vm_agent.cpp`'s.
  - CUDA PyTorch (for experiments only) is in `~/venvs/vm-gpu`; the project venv keeps CPU torch.
  - Use 64 threads per run. Acting is about 2× faster than with 128, and two runs fit on the
    machine at once.
  - Expect about 1.7–2.0k env-steps/s per run with 4 PPO epochs.
- **Information hygiene.** The model receives only: the image (uint8), the drives (zeros unless
  `env.drives`), the previous executed action, and optionally the previous reward. `info["gt_*"]`
  and the env state are for evaluation and scoring only.
- **Context = block.** Contexts restart at episode starts and every `ctx` (32) steps. Training
  sequences are exactly those blocks, so acting and training give bitwise-identical outputs (tested).
- **Every gradient is verified** against the PyTorch reference (`tests/test_model_reference.py`,
  about 1e-7 relative error per tensor). Re-run it after touching any op.
- **Prediction is auxiliary only.** It is never rewarded. Plain pixel MSE from a global latent
  ignores the 1%-of-pixels cursor. The recipe that learns action consequences reward-free (exp
  vm-00001) is:
  - `model.coord=1`, `model.pred_residual=1`, `model.pred_skip=1`
  - `ppo.pred_changed_weight=10`
  - enough updates: `model.ctx=8` with 32 minibatches, lr 1e-3
  - optionally the inverse-dynamics head: `model.inv_hidden=128`, `ppo.inv_coef=0.1`, about 2–4×
    faster. It predicts the own executed (dx, dy) from consecutive *visual features*, never from
    tokens, which contain the previous action.
  See `configs/P_babble_inv.json`.
- **Latent dynamics heads (`model.dyn_hidden`) must not train the encoder.** Matching imagined to
  encoded latents with gradients into the encoder collapses the features. Even a decoder on real
  latents alone shrank them until the cursor was no longer decodable (exp vm-00002). The heads
  read a detached v.
- **The self actor (`online.actor=self`) needs replay.** With the newest window only (batch 1), its
  encoder features blow up (norm 10²–10⁵ by 100k steps in 5 of 6 runs, vm-00006), and the drives
  and command vanish from the tokens. There is no weight decay (`ppo.weight_decay=0`). Even with
  replay, its features lose the cursor over training (vm-00007); check with
  `analyze_self_actor.py probe`. The cause is the move loss: detach it (`ppo.pi_detach=1`). To aim, the
  head needs a hidden layer (`model.pi_hidden=128`), so the hindsight command can steer it: with inverse
  dynamics the basic agent then reaches test success 0.63–0.82 at 50k (vm-00008 DMI).
- **A detached head still shares the gradient-norm clip** with the rest (`ppo.max_grad_norm`): its large
  move-loss gradient scales every other update down. `ppo.pi_own_clip=1` clips the heads by their own norm
  (found in vm-00009: a detached move loss slowed the planner agent's early learning).
- **Frozen checkpoints understate an online learner** (vm-00005). L's frozen planner misses 1–19%
  of episodes, while the same weights, still learning, miss almost none: errors are corrected
  within steps. To measure the agent, continue it with learning on (`online.py --init CKPT`; lr 0
  is the frozen control). `plan.py --explore-gain/--explore-eps` adds online.py's acting rule.
- **Run names:** `train.py --set name=X` overrides the config's name. Experiment Makefiles use
  it so their analysis globs find the runs.
- **Checkpoint header.** Config ints sit in slots 2–19 and n_params/has_opt/step in 20–22.
  Extension fields go at 32+ (`pred_residual` 32, `pred_skip` 33, `inv_hidden` 34, `dyn_hidden` 35,
  `one_frame` 36, `pi_hidden` 37, `patch` 38, `act_token` 39). Never append into slot 20.
- **Patch tokens act through `vm_forward`** on the context window (the basic agent already does), so
  they need no KV cache: `vm_act` and `vm_encode` refuse patch mode, and so does the planner (it imagines
  with the CNN model's latent dynamics). Attention is block-causal: a token sees all tokens of its own
  step and of earlier steps.
- `make` builds `libvmagent.so` under a temporary name and renames it, so running trainers are not
  disturbed by a rebuild.
- **`-march=native` follows the VM's CPU, and the VM's CPU changed on 2026-12-08** (the owner enabled AVX: the host's AMD EPYC 7702P is
  passed through, with AVX, AVX2 and FMA and no AVX-512; before that SSE4.2 only). `libvmagent.so`, `test_vm_agent` and `bench_vm_agent` were
  built again that day. Checked: the universal model's forward gives the same outputs bit for bit with the library built before, one built
  with `-mno-avx` and the new one (`-ffp-contract=off` keeps FMA out; the hand-written kernels are still SSE); the C++ tests pass; the 41 test
  files that need no card give the same 893 passed, 2 skipped with both. Measured on a quiet machine: the forward of two windows of 16 ticks
  (`configs/W1_discs.json`, 16 threads) 1.25 s against 2.19 s with the library built before and 1.46 s built that day with `-mno-avx` (most of
  the gain is the compiler knowing the real CPU, not AVX); the old default model's update about 1.2 times faster (`make bench`), its acting
  the same; the 41 test files take the same 382 s. **A life is not faster:** lives and scoring compute on the GPU (the disc world's step is
  0.25 ms of a tick of 48.5 ms), and `libvmcuda.so`'s host code is built without `-march`. **A library built on this CPU dies with `Illegal
  instruction` where AVX is missing** (the VM's CPU type changed back, another host): run `make -B libvmagent.so test_vm_agent bench_vm_agent`
  there. numpy and both PyTorch installs pick their code path at run time and need nothing. The whole dev suite with the new library, run that
  evening on the RTX 3090: 2,484 passed, 38 skipped, as before the rebuild.
- **Small updates are frame-parallel.** With fewer sequences than threads, `loss_and_grads_frames`
  and `vm_forward` spread per-frame encoder and decoder work over threads, for any `ctx`. Larger
  minibatches use one thread per sequence. Both paths are covered by the reference gradient tests
  (run at 4 and 16 threads).
- **Testing a new build while experiments run:** build it to another path, run
  `VM_AGENT_LIB=that.so pytest`, and only then `make`.

## MuJoCo

**MuJoCo** (`dev/venv`, installed by hand, not by `make setup`): until 2026-12-08 this VM's CPU had no AVX, and the PyPI wheel died with `Illegal
instruction` on import (not tried since; the source build below works with and without AVX and stays). MuJoCo 3.17.0 is built from source: the library in `~/src/mujoco` with `-DMUJOCO_ENABLE_AVX=OFF
-DMUJOCO_ENABLE_AVX_INTRINSICS=OFF`, installed in `~/opt/mujoco-3.17.0`; the bindings from PyPI's sdist in `~/src/sdist/mujoco-3.17.0`, patched in
`mujoco/CMakeLists.txt` (`set(AVX_COMPILE_OPTIONS)` in place of `get_avx_compile_options`; `GLFW_BUILD_WAYLAND` and `GLFW_BUILD_X11` OFF after
`project()`), built with `pip wheel . --no-deps --no-build-isolation`, `MUJOCO_PATH`, `MUJOCO_PLUGIN_PATH` and the real cmake binary on PATH; the
wheel is in `~/src/sdist/wheel`. Headless only, no viewer: render with `MUJOCO_GL=egl` and `CUDA_DEVICE_ORDER=PCI_BUS_ID MUJOCO_EGL_DEVICE_ID=N`.
