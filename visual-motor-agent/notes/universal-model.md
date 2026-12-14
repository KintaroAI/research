# The universal model as built, `lifetime.py`, the CUDA code

The universal model's options (`model.universal`, the instinct, the lookahead, self-forcing, memory, the text world), `lifetime.py`, `src/vm_cuda.cu`, the reference and the configs.

Moved word for word from `visual-motor-agent/CLAUDE.md` on 2026-12-13 (lines 466 to 518 of the file as tagged `exp/vm-00152`), so that file stays short. New entries for this line of work go here; `../CLAUDE.md` keeps one line that points to them.

## Contents

- The universal model
- `lifetime.py` (task 00020, `../ARCHITECTURE.md`): the self actor with N parallel bodies
- `src/vm_cuda.cu`, `src/vm_cuda.h`, `cuda_lib.py` (tasks 00011, 00012): the basic agent's
- `reference/torch_reference.py`: float64 PyTorch re-implementation, used by the tests (an
- `configs/*.json`: runs from the plan's experiment matrix (A–F) plus reward-free babbling

## Entries

- **The universal model** (task 00023, `../ARCHITECTURE.md`; as built, with every parameter and buffer: `../ARCHITECTURE_REVIEW.md`): `model.universal=1` with `model.patch`: one token
  format, fully causal next-token prediction, one head, two-hot cross-entropy over `model.bins`; `model.gray=1` reads one
  channel per patch (task 00024). Start from `configs/U_default.json` (vm-00054's QNA, the default since 2026-10-31: four
  quadrant transformers, gain, age key, ring, the egocentric touch world without overlaps, log summaries `band_win = 1` since 2026-11-02, vm-00073; `lifetime.py`);
  `configs/U_universal.json` is the one-model form (grayscale world, checkerboard poison, dots, the instinct). Its forward is `Agent.forward_uni` / `CudaModel.forward_uni`; `vm_forward` refuses it.
  `online.click_bias` is skipped for models without a policy head (it used to write into the next parameter).
  Surprise gating (task 00028): `online.store_surprise` with the universal model on the GPU; a step's surprise is its
  largest token cross-entropy relative to that slot's recent mean (`GatedMemory.note_tokens`, read one tick late from
  `CudaModel.uni_token_ce`, after acting). Once long-term memory is full, `online.ltm_evict` (task 00031) says what a
  stored chunk replaces: `oldest` (the ring, default) or `reservoir` (a uniform sample of the life); vm-00025: in a
  life longer than the memory, surprise gating with the ring is the rule that avoids traps. The text world (task 00032):
  `env.kind = text` (`world/text_world.py`, made by `world.make_config` / `make_world`, which `lifetime.py` uses):
  Tiny Shakespeare as grey pages, configs `T_text_A.json` (64 letters in one 8x8 patch token) and `T_text_B.json`
  (one 2x2 letter per token), `bins = 256`, `pred_img = 8` (unused by the universal model but validated: it must
  divide `img`). `eval_predict.py` scores any world's held-out prediction (nats per value; text: per letter);
  `reference/char_gpt.py` (run with `~/venvs/vm-gpu/bin/python`) is the classical character-level GPT on the same
  windows. `model.in_bins = 1` (task 00036, vm-00030): bin-embedding input, `W_in` d x (V * bins) over each used value's
  two-hot bins (init 0.02), in C++, CUDA and the reference; header slot 43. Set in every universal config since task 00037 (vm-00031: with surprise-gated memory no 500k-tick life was trapped). The corpus is read from `../llm-fundamentals/dev/data/tinyshakespeare/input.txt` (`./venv/bin/python prepare_tinyshakespeare.py` there downloads it). The instinct's horizon (task 00029): `online.instinct_h` (1: one step)
  holds each candidate for H steps, imagined by the model (`online.uni_lookahead`, Jacobi decoding); it costs
  (H − 1)·J + 1 forward passes per tick. Task 00107 (vm-00096): with the quarter pieces each imagines only its own block,
  the rest of the frame kept as the current one; H > 1 needs `online.ring = 0` (the ring refuses it; ring and full windows
  are not the same, `tests/test_ring.py`), and `eval_hunger.Life` then acts on full windows of the last ctx steps. In the
  inertia world H = 4 costs 3.6 times H = 1 with J = 2, 2.4 times with J = 1 (one life on the 4090). With the meal
  label (`body_label`) and H > 1 the score is `online.dream_return` (task 00127: each imagined step's meal and poison read
  from the predicted hunger by the stored label's rule, then the H-th move's label; `gamma` required, `meal_size`
  refused); the move made is then scored by a full pass (`uni_candidates` reuses the last pass and refuses a mismatched
  batch). vm-00114: frozen, H = 4 hurts in the food world (−16% food, +47% poison) and in Breakout (−.10 hit share);
  the dreamed hunger and label are noise at 4 ticks (`analyze_lookahead.py`). `online.instinct_decode=mode` (GPU) decodes imagined pixels by their most probable
  bin instead of the mean (its bin centres are not the world's grey levels: use `pair`, task 00038, the most probable
  bin and its more probable neighbour, weighted: sharp, and exact for two-hot values); Self-forcing (task 00039, lifetime.py on the GPU): `online.sf_windows` replayed windows per update
  get their last 1..`sf_steps` steps' inputs (frame and body) from the model's own predictions (`online.dream_inputs`:
  `sf_jacobi` Jacobi iterations, pair decoding; moves stay real), the targets stay real (`CudaModel.set_uni_inputs`); `online.sf_beside=1`
  (task 00152): the dreamed windows are copies added to the update; `online.sf_fixed=1`: exactly `sf_steps` dreamed steps;
  8 windows of up to 3 steps cost ~70% of the speed (29 ticks/s per lifetime). `eval_dream.py` measures the dream:
  the frozen agent forages, then the model dreams 16 steps with the real moves that followed (pixels exactly right,
  cursor lost / distance, hunger error per dream step). `reference/text_dream.py` (task 00040, `~/venvs/vm-gpu`): the text world's dream is generation;
  the universal model and the classical GPT continue the same val contexts, greedy and sampled, scored by both (a letter's
  probability: the mean of its glyph values' log-probabilities; eval_predict's `nll_glyph` sums them, a temperature of 1 / V). imagined frames lose the moving cursor either way (task 00029). `online.py --eval-tests forage --eval-worlds 16 --eval-horizon 4` keeps
  the frozen test affordable.
  Speed (task 00026): the instinct's candidates reuse the policy pass's keys and values (`CudaModel.uni_candidates`),
  the universal model's batches carry no next frames, and `lifetime.py` reads the update's stats every
  `online.stats_every` ticks: 178 ticks/s for a gray lifetime with the instinct alone on the RTX 4090.
- `lifetime.py` (task 00020, `../ARCHITECTURE.md`): the self actor with N parallel bodies early in life
  (`online.bodies`, `bodies_hold`, `bodies_halve`; one shared long-term memory, `ChunkStore`), the signed hindsight
  command (`online.goal_mode=delta`) and exploration decay. With one body it reproduces `online.py` bit for bit.
  `model.act_token=1` (patch models): a learned query token per step that the policy reads, trained by its own
  predictions of the next drives and the coarse next frame (`ppo.act_coef`). `analyze_patch.py`: coupling (attention between patches), action sensitivity and probes
  per kind of token.
- `src/vm_cuda.cu`, `src/vm_cuda.h`, `cuda_lib.py` (tasks 00011, 00012): the basic agent's forward pass and
  update on the GPU (`make libvmcuda.so`, `online.device=cuda`).
- `reference/torch_reference.py`: float64 PyTorch re-implementation, used by the tests (and by
  `analyze_patch.py tokens` for all token outputs).
- `configs/*.json`: runs from the plan's experiment matrix (A–F) plus reward-free babbling (P_*).
