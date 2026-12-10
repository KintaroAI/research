# The Target Architecture: One Universal Model, One Lifetime

**Date:** 2026-10-25
**Status:** Design (universal model; not yet built). The earlier design with per-type heads, a detached policy and an
act token (vm-00016) is preserved in git (`exp/vm-00016`, this file's history); §12 says what changed and why.

## 1. Goals, in Order

1. **A universal model.** One network that treats everything it senses and does the same way: the same kind of token,
   the same prediction, the same loss, the same gradient path. No special handling for one kind of token (no detached
   heads, no per-type losses or weights, no per-type output heads). Special cases are where the earlier designs broke:
   each fix made the next one necessary (§12).
2. **Good prediction.** The model predicts the next of everything: the next frame at full resolution, its own next
   drives, its own next move. Prediction quality is measured directly (vm-00017's click test, frame error where pixels
   change, token probes).
3. **Basic motivation (instincts).** A minimal drive, here "lower my hunger", acts through the model's own predictions
   (§6), not through a separate network, a reward or a special loss.

Behaviour is not the primary goal at this stage; whether the predictions are right is.

## 2. Principles

- **Prediction is the only teacher.** Every token's output predicts the next token. Nothing is rewarded.
- **One lifetime.** One agent, one world that never resets; it acts and learns on every tick (§7).
- **Many bodies early, one brain throughout.** The same weights may drive many bodies in parallel worlds at the
  start, shrinking to one (vm-00016: the strongest basic agent so far).
- **The model senses only what a body would:** the RGB frame, its drives, its own previous move. True positions are
  for scoring only.
- **The model does not know its world** (the owner's, 2026-10-26): pixels and text (task 00032) are interchangeable;
  only the world draws its state into a frame. Nothing in the model treats one kind of world differently. When a world
  shows a limitation of the model, the model is changed so that it goes away for every world alike.

## 3. The World

- 64×64 RGB, a continual torus: a new red circle appears after each one eaten; nothing resets (vm-00011).
- Food: clicking the solid disc relieves hunger. Poison: clicking a checkerboard disc (every other pixel missing,
  `env.hazard_pattern="checker"`) adds 0.5 to hunger (`env.hazard_click_add`, vm-00018); contact alone costs nothing.
- **Grayscale** (`env.gray`, task 00024): food and poison differ by texture, not colour, and every patch is one channel,
  a third of the values to encode and predict.
- **Eight moving grey dots** (`env.distractors=8`, vm-00010): content and motion the agent does not cause, so it must
  work out which moving thing obeys its moves.
- All of this is the universal model's default world: `dev/configs/U_universal.json`.
- **The text world** (`world/text_world.py`, task 00032): a text as grey pages, a letter as a brightness (letter k of
  the sorted alphabet at level round(k · 255 / (n − 1))), each step the next page; drives 0, moves ignored. The same
  model, unchanged, with `bins = 256` (every grey level a bin centre, so a value's prediction is a softmax over
  letters); its prediction is measured in nats per letter against a classical character-level GPT of the same size
  (`reference/char_gpt.py`, `eval_predict.py`).
- Slow hunger (0.001 per step) so that hunger rarely sits at its cap of 1, where changes leave no trace (vm-00015).

## 4. Tokens: One Format for Everything

Every token carries a **value vector** of V = 64 numbers in [0, 1] (`model.gray=1`; 192 with RGB), with a mask for
the numbers it does not use:

| Slot | Per step | Values (in [0, 1]) |
|---|---|---|
| body | 1 | hunger, restlessness (2 used) |
| patch 1..64 | 64 | an 8×8 grayscale patch of the 64×64 frame, row by row: 64 (pixels / 255; RGB: 8·8·3 = 192) |
| move | 1 | the executed move: (dx + 1)/2, (dy + 1)/2, click (3 used) |

That is 66 tokens per step, 528 per window of 8 steps.

**One scale for every value.** Each value is mapped to [0, 1] by its fixed, known range (pixels / 255, hunger and
restlessness as they are, (dx + 1)/2, the click as 0 or 1; never by data statistics), so no kind of input is larger
than another: raw 0–255 pixels beside a hunger in [0, 1] would let the pixels dominate the shared weights. At the
input the values are centred, `values − 0.5`, in [−0.5, 0.5]; unused (masked) entries are 0, and a mask is passed to
the loss, not to the input. The outputs predict the same [0, 1] values (§5).

**One input map for all:** `x = W_in · values + b + slot[s] + step[t − window start]`, with one shared `W_in` (192 → d).
`slot[s]` is a learned embedding per slot (66 of them: the body, each patch position, the move); the patch slots start
from a 2D sine-cosine code of the patch centre. The slot embedding is the only thing that says what a token is, as a
position embedding is in an LLM. The cost of sharing `W_in`: hunger enters through the same weights as pixel 0 of a
patch, and the network must separate them using the slot embedding. `model.uni_chan` (task 00075) removes this cost: the body's and the move's values get their own rows in `W_in` and `W_out`; off by default until vm-00066 reads.

## 5. One Prediction, One Loss

**The sequence is fully causal, as in an LLM:** each step is `body_t, patch_1,t … patch_64,t, move_t`, and every token
predicts **the next token's values**. That one rule covers everything:

| Token | predicts | which is |
|---|---|---|
| body_t | patch_1,t | the first patch of the frame, from the past and the drives |
| patch_i,t | patch_i+1,t | the rest of the frame, patch by patch |
| patch_64,t | move_t | **the policy**: the next move, from the whole observation |
| move_t | body_t+1 | **the consequence for the body**: next hunger, given the move just made |
| (then) | patch_1..64,t+1 | the next frame, with the move in context, at full resolution |

- **One output head** shared by every position: LayerNorm → linear (d → V·K). Each value gets K = 32 logits, a
  probability over 32 bins of [0, 1]. Values the next token does not use are masked out of the loss.
- **One loss: two-hot cross-entropy.** A target value between two bin centres puts its probability on those two bins in
  proportion to its distance, so values finer than a bin (hunger rises by 0.001 per step) are still learned. Each
  token's loss is the mean over its used values; the total is the mean over tokens. Every token counts the same; there
  are no hand-set weights. Cross-entropy also scores a surprising change by its probability, not its size: the small
  but systematic effects that squared error drowned (hazard contact, vm-00013–15) count.
- **Predicted values** (for acting and for analysis) are the expected bin centre.
- **Nothing is detached.** One gradient-norm clip for everything.

Why the move loss should no longer erase the scene (a hypothesis, §10): the erasing (vm-00007/14) came from the move
loss being a separate objective whose gradient was hundreds of times larger than the pixel loss. Here the move is one
token of 66 per step, in the same units as every other token.

## 6. Acting: the Model's Own Prediction, Plus One Instinct

- **The policy is the model's prediction of its own next move:** the distribution the token patch_64,t predicts for
  move_t.
- **The instinct (hunger) acts by one-step lookahead with the same model:** sample M candidate moves (M = 16) from
  that distribution; for each, put it in the move_t slot and read the predicted next hunger from the move token's
  output (the prediction of body_t+1); make the candidate with the lowest predicted hunger. One batched forward pass
  for the M candidates. Where every candidate predicts the same hunger (most of the time: away from a circle), the
  choice is the model's first sample, so the agent acts as its policy.
- **The instinct teaches the policy through ordinary prediction:** the move made is the move_t token in memory, and the
  model learns to predict its own moves, so what the instinct chose becomes habit (as the planner taught a habit in
  vm-00009).
- **Exploration** comes from the model's own uncertainty (its move distribution is broad at birth), with no babbling
  rule. If the agent's moves collapse (the earlier agents drifted into never clicking without babbling), that is a
  finding to fix generally, e.g. by an entropy floor that applies to every token's distribution.
- One step ahead only reaches what one move can change: a click on food or poison, not the approach to a far circle.
- **Longer lookahead (task 00029, `online.instinct_h`):** each candidate is held for H steps and scored by the
  predicted hunger after the last. The steps after the first are imagined by the model itself: the body from the move
  token's prediction, the patches decoded from the model's own expected values by Jacobi iteration from the current
  frame (`online.instinct_jacobi` passes per step; patches + 1 passes are exactly sequential decoding). Only the first
  move is made; the next tick plans again.

## 7. Learning: One Update per Tick, Many Bodies at First

```
every tick:
  each body b:  its window → the move (policy + instinct) ;  its world steps ;  the transition is stored
  one gradient step on:  the newest window of every body  +  windows replayed from memory
```

- One AdamW update per tick, lr 3e-4. The newest window is always in the batch; replayed windows keep it stable
  (vm-00006).
- Parallel bodies: 32 for the first 10k ticks, halving every 5k down to one (vm-00016: test episodes 0.91–0.98, forage
  rate 1.8× a single body). The weights, optimizer and memory carry through. vm-00018 separates the extra experience
  from the bigger batch.

## 8. Memory

| Kind | What | Size |
|---|---|---|
| working | the attention window | 8 steps (528 tokens) |
| short-term | each body's recent steps | 256 steps per body |
| long-term | 8-step chunks, shared by all bodies | 100k steps |
| weights | everything learned | 0.68M parameters in grayscale (the output head 0.26M; RGB: 1.22M, head 0.79M) |

- To begin with, long-term memory keeps every chunk (vm-00007's uniform control). A universal salience rule is the
  model's own surprise, which counts every kind of token the same way. Gating by hunger relief is a special case and
  is dropped.
- **Surprise gating (task 00028, `online.store_surprise` on the GPU):** each token's cross-entropy in the update that
  trains on its step (as the newest window), divided by that slot's mean over the last `surprise_window` steps; a
  step's surprise is the largest ratio, a chunk's its largest step's; the top fraction of recent chunks is kept. A
  token is surprising when it is much more surprising than usual for its own slot, whatever kind it is.

## 9. To Do Later

- **Candidate defaults, not applied yet (the owner, 2026-11-12):** `model.n_layer = 8` (vm-00084, vm-00086, vm-00088: K4D8 89.1 ± 8.2 food over 12 seeds) and `online.instinct_tol = 0.002` (vm-00089: K4D8T 137.3 ± 15.8, +48 ± 21 over K4D8). `dev/configs/U_default.json` still has 2 layers and 0.005; until it changes, experiments set both with `--set`. The best tolerance (0.001, 0, or one that follows the scale) is not yet measured.

- **Learned embedding selection, as in a text LLM** (the user's idea, 2026-10-25): in an LLM a token id selects a row of
  a randomly initialized, trainable embedding table, so the token and its embedding are decoupled. Here: a table of E
  learned embeddings (random at birth) and a small trainable network that reads a token's values and chooses among
  them, softly (a softmax over the E rows, weighting them) or hard (the argmax, with a straight-through gradient). The
  embedding is then `Σ_e softmax(g(values))_e · table_e + slot + step` instead of `W_in · values`. What a token *is*
  becomes a learned choice from a vocabulary of embeddings. It replaces only the input map; the rest stays universal.
  The hard version with a reconstruction target is the VQ codebook below.
- **Learned discrete tokens: a patch tokenizer (VQ-VAE or FSQ)** (to test; the owner, 2026-10-26): one
  encoder → bottleneck → decoder for every token's values, trained to reconstruct them; the bottleneck snapped to one of
  K codes (a learned codebook, VQ-VAE; or FSQ: a few latent numbers each rounded to a few levels, e.g. 8·8·8·5·5·5 =
  64,000 codes, no codebook to collapse). The code is the token: an embedding table in, a softmax over K out, as GPT-2.
  Gains: a coherent joint prediction of a whole patch (the cursor here *or* there, not a per-pixel smear: task 00029),
  an embedding per code (vm-00027: faster learning), one loss in nats per token for every world. Risks:
  - **Rate allocation (the owner's concern):** reconstruction error spends codes where variation is large (patches),
    so low-variance tokens (the body: hunger drifting 0.001 per step) get few codes and lose their fine changes, though
    they matter most to the instinct. Universal countermeasures, the same for every token: each token's reconstruction
    loss is the mean over its own values (as the prediction loss); each value slot normalized by its own running spread
    before encoding; FSQ's fixed levels (no token type takes codes from another); residual quantization (a second,
    finer code) only if still short.
  - Codebook collapse (VQ): k-means initialisation, running-average codebook updates, dead-code restarts; or FSQ.
  - Lossy: small things (the 3-pixel cursor) may merge into the background's code.
  - Online learning: code meanings drift under the transformer; train the tokenizer first, or update it slowly.
  - **Two arms to compare:** (a) one tokenizer shared by all slots, the embedding = code embedding + slot embedding;
    (b) **a tokenizer per slot** (the owner's idea, 2026-10-26): slot i has its own small codebook of K codes, and the
    token index is i·K + j, so the embedding table learns content and position jointly and no slot can take codes from
    another (it answers the rate-allocation risk directly). Its costs: no sharing across positions (an edge at patch 5
    and at patch 37 get unrelated codes and embeddings; each slot learns from 1/64 of the patches), and K must cover a
    slot's contents (10 codes cannot hold the cursor's 64 positions or 65 letters: several small codes per slot, as
    FSQ, would). Expected: (b) wins on the body and move tokens, (a) on patches.
  Checks: reconstruction error and codes used per token type; hunger resolution (the smallest hunger difference that
  changes the code, against today's 32 bins: 0.03); whether relief and poison jumps and the cursor survive the round
  trip. The bins of today are already a fixed per-value quantizer; the tokenizer's gain is for patches.
- **An analogue of GPT-2's `wte`: one matrix for input and output** (the owner, 2026-10-27). GPT-2 embeds a token with a
  row of `wte` and scores the next token with the same rows (logits = h · `wte`ᵀ). With the bin-embedding input
  (`model.in_bins`, vm-00030) our two maps already have transposed shapes: `W_in` d × (V·K) embeds "value j at bin k",
  `W_out` (V·K) × d scores "the next token's value j at bin k". Tie them (`W_out = W_inᵀ`, own biases kept; a flag such
  as `model.tie_io`, the two gradients summed into the one matrix in C++, CUDA and the reference). Gains: every bin's row
  is trained at every position through the output, also bins rarely seen as input (rare grey levels, rare letters);
  one meaning per bin, the same for every world; ~28% fewer parameters (262k of 933k). Doubts: 32 bins per value is a
  small vocabulary next to GPT-2's 50k, so less to gain; a value position j is shared by every token type (pixel j,
  a drive, a move component) in both maps already, the slot embedding telling them apart. Test: the text world against
  the classical GPT (prediction, nats per letter) and the egocentric touch world (prediction, foraging), 3 seeds, tied
  against untied. With a learned tokenizer (above) the tied matrix is the code embedding table, exactly as `wte`.
- **A faster lookahead:** the imagined steps recompute the whole window for every candidate and pass; the real
  prefix is the same for all of them, so its keys and values could be cached once per tick (as the one-step
  candidates do).
- **Hindsight before bootstrapping** (for the meal label of task 00108; the owner, 2026-11-17: store it, try the simple
  one-step version first).
  - **The idea:** the replay memory holds what really happened after each stored tick. When a meal really came k
    ticks after a stored tick, its label can be the exact value: 0.95^k, less the penalties met on the way. That
    replaces waiting for the model's one-step predictions to carry the meal back k ticks, one tick per replay.
  - **Only past what is stored** does the model's own prediction fill in (an n-step return). The present hunger label
    already does this for 4 ticks (`online.value_n`).
  - **Gains:** the meal's value reaches far back at once, and the label carries no bias from the model's own errors.
    Try it if the one-step label learns too slowly.
- **Moving costs energy** (the owner, 2026-11-17): hunger should rise with movement, so that standing still becomes an
  option and eating all the time has a price.
  - `env.turn_cost` prices only changes of move; a cost per pixel moved (or per push, with inertia) would be new.
  - With the meal label (task 00108) such a cost needs no change to the label: it is a rise in hunger, and every rise
    is a penalty.
- **Two labels, meal and poison apart** (task 00108): one label holding both means that weighing it by hunger (need)
  also weakens poison avoidance when sated. Two predicted values, the next meal's nearness and the poison ahead, would
  let need weigh the meal alone.
- **Action repeat: decide every k ticks and hold the move** (the owner, 2026-11-17; from DQN, which held each action
  for 4 emulator frames, so that every decision was a short course).
  - **Why:** in the world with inertia (vm-00095) one push moves the body's next position by at most 1 px per axis, so
    the one-move instinct compares candidates that barely differ and overrides most moves. A push held for 4 ticks moves
    the body up to 10 px.
  - **Against the imagined horizon:** vm-00096 (task 00107) holds each candidate for 4 imagined ticks but re-decides
    every tick, at 2.4–3.6 times the acting cost. Action repeat is the cheap counterpart: real commitments, no
    imagination, and a decision only every k ticks (1/k of the acting).
  - **Two forms:**
    - (a) **The agent repeats** (a new option such as `online.act_every = k`): the world and the model still see every
      tick and learn from each (the held move is the move token); only the decision, the policy pass and the instinct,
      comes every k ticks.
    - (b) **The world skips frames** (DQN's form, an `env` option): one agent step is k world ticks; the model sees
      every k-th frame, touches and hunger add up over the k ticks, and a context of 8 steps covers 8k ticks. The time
      scale of prediction changes too.
  - **The test:** k = 4 (the inertia constant) in the world with inertia from birth, against vm-00096's IR and IH.
    - If action repeat matches IH, the commitment helped, not the imagination.
    - If IH wins, imagining the course matters.
    - Then in the world without inertia: does committing cost the agent its fine aim at food?
  - **Run in Breakout, form (a), k = 4 (vm-00118, 2026-11-26): negative.** The label orders held moves better (.688
    against .618 in the last 8 ticks before a landing), but the play falls by .065 ± .053: one decision in 4 ticks
    corrects less than four, and a paddle that never slows down cannot stay under the ball once its move is held. So
    committing does cost the fine aim, in Breakout. The test above, in the world with inertia, has not been run.
  - **A side effect to remember:** the candidates are sampled from the model's own move prediction, and with held
    moves its target is mostly a repeat, so more than half of the candidates at a deciding tick are the move being
    held (.567 against .094). No compute was saved either: the instinct still ran on held ticks.
- **Reusing the sliding window while acting** (the owner, 2026-10-30). Each tick now shifts the window by one step and
  recomputes everything: the last 7 raw frames (from the short-term buffer; tokens are never stored) plus the new one,
  a full pass over 8 steps. 7/8 of the input is the same as on the last tick, but the work is not saved.
  - **Input cache (cheap, exact, no model change):** a token's input, `W_in · values + slot`, does not depend on
    history; keep it in a ring per step and add only the step embedding. Skips the thumbnails and `W_in` for 7 steps.
  - **Key and value ring (a model change):** a new tick's tokens read the old tokens' keys and values, per layer, as
    `uni_candidates` does within a tick; the new step overwrites the oldest (~1.4 MB for 87 tokens per step). Attention
    ~4× cheaper, the rest ~8×. It needs two things:
    1. **Positions that do not move.** The step embedding is a position in the window, added into the token, so every
       old token changes on a shift. Position must become relative, applied inside attention from the two tokens' age
       difference: `age = t_reader − t_token`, 0..7. The slot (which token of a tick) never changes and stays in the
       token. The options (the owner, 2026-10-30):
       | method | added when reading | parameters | what it can express |
       |---|---|---|---|
       | age bias | `score += b[head, age]` | 8 per head | recent tokens matter more, the same for every reader |
       | **age key** (task 00062) | `score += q · e[age]` | 8 vectors, the shape of the step embedding | each reader decides how much it cares about age |
       | age key and value | also `v + f[age]` | 16 vectors | the output also knows how old its source is |
       | RoPE | q and k rotated by an angle set by the tick | none | age without limit; the rotation must be built into Q and K |
    2. **A decision on acting against training.** Dropping the oldest step changes what later tokens would have
       attended to, so the reuse is not the same computation: a cached token keeps what it saw when it was new, and
       information reaches further back than 8 steps (2 layers: up to ~2 windows). Probably useful, as a longer memory,
       but a training window computes from scratch, its first tokens with no context. To match them, training needs a
       warm-up of steps without a loss at the start of each window, at the cost of slower updates.
  - **Where it pays:** the update (8 windows, forward and backward) likely takes most of a learning tick (not measured:
    measure the split first), so it matters little while learning every tick. It matters for acting alone, as in the
    estimate of ~1,000 ticks/s, or if acting and learning separate. Order: input cache when speed matters; the ring
    when acting is separated from learning, or for longer memory.
- **How many pieces decide one move** (the owner, 2026-10-30). Randomness as such does not matter while the model
  learns; what matters is how the decisions of 4 or more pieces are addressed. Picking one still feels loose: many
  outcomes can hold the same potential hunger, and choosing among them is close to random. To think through later.
  - **What is known** (vm-00051, tasks 00059, 00060; frozen numbers are on QG's weights):
    - The rule teaches: every piece learns to predict the move made, so a rule must be judged by whole lifetimes.
      A random winner on QG's frozen weights keeps 38.3 food; a lifetime with a random winner makes 13.4.
    - The feedback: the mean shrinks proposals (8.8 food), the largest per axis saturates them (27.5 food, 21.9
      poison), a whole proposal made unchanged keeps their size.
    - Ties: the pieces' predicted hungers differ by more than 0.005 on only ~26% of ticks. On the other ~74%, gain chooses
      by noise.
    - The winner's curse: the lowest of the pieces' own predictions favours the piece that misses a danger. The mover
      foresaw ~1% of its 339 poison touches; another piece did in 60%.
    - Cost: scoring every move by every piece is S² one-token steps per tick, which does not stay cheap at many pieces (~13% of a tick at four pieces).
    - Lifetimes on one build (vm-00063, eight seeds, last 20k): council has a third of gain's poison with no food lost that eight seeds can show. A fixed convention for ties beats a random one: rank with ties to the lowest piece makes 33.0 food, with fair ties 24.9. Arbitrary choices should be consistent.
    - More pieces (vm-00064, eight seeds, last 20k): at 16 pieces gain makes 57.0 food against 28.7, with 5.7 poison against 3.9; council keeps its food with 0.62 poison against 1.30, and the lowest hunger of all. A piece of the sixteen drawn at random makes 53 food, so the rise is in the pieces and not in the choosing, and gain no longer cuts poison against that random piece. Why smaller pieces aim better is open. At 64 pieces, one transformer per patch (vm-00065): food stays level under gain, 56.5 against 57.0, for about 4 times the compute, so 16 stays the split to use. What gain adds on poison over a random piece goes −1.8, 0.0, +2.7 at 4, 16 and 64 pieces; council holds at 0.65 poison.
  - **Algorithms to try:**
    | algorithm | how it chooses | answers | open risk |
    |---|---|---|---|
    | gain | the lowest own predicted hunger | the default (lifetime: 28.7 ± 5.7 food, 3.90 ± 0.47 poison) | ties; the winner's curse |
    | council | every piece scores every move, the lowest mean | the curse (lifetime: **32.8 ± 10.4, 1.30 ± 0.45**, the best so far) | S² scores |
    | veto | the lowest worst score | the curse, more strictly (lifetime: 19.3 ± 5.5, 1.66 ± 0.66) | tried: council's poison, less food |
    | pessimism | the lowest mean + λ · spread of the scores | disagreement as a warning (lifetime, λ 1: 17.6 ± 6.9, 1.70 ± 0.69) | tried: as veto |
    | rank vote (Borda) | each piece ranks the moves, the ranks add | scores of different scale; a piece's bias (lifetime: `rank_first` 33.0 ± 5.7, 1.88 ± 0.61; `rank`, fair ties, 24.9 ± 6.8, 2.90 ± 1.41) | discards how much better a move is |
    | confidence on ties | gain, the sharpest move prediction on a tie | ties (frozen 43.5, 5.8; lifetime 32.1 ± 7.1, 7.77 ± 1.93) | tried: a habit spreads, poison doubles |
    | staying on ties | gain, the last winner on a tie | commitment | frozen: nothing (paths no smoother) |
    | mean of the tied | average only the proposals within a tie | ties, without arbitrary choice | cancels opposite proposals, shrinks them |
    | soft selection | a mean weighted by softmin(predicted hunger) | spans mean and gain by a temperature (lifetime at 0.01: 8.7 ± 5.1, 7.49 ± 1.46, the mean's level) | a much lower temperature is untried |
    | direction vote | proposals vote in direction bins; the fullest bin decides, its mean is made | ties, opposite proposals | the bin size; loses precise moves |
    | population code | each piece has preferred directions; a move is their activity-weighted sum (as motor cortex) | a fixed split without fixed roles | the shrinking of any mean |
    | negotiation | pieces take turns: each sees earlier proposals (move tokens) before proposing | coordination itself | order; more passes per tick |
    | arbiter | a small model at the pyramid's top reads the pieces' proposals and picks or mixes | a learned rule | what trains it, with no reward |
  - **Checks for any of them:** food and poison over a whole lifetime against QG, three seeds; proposal size stable; the
    share of ticks decided by noise; scores per tick against S, since the point of the pieces is to cut compute.
- **Other instincts** (restlessness) through the same one-step lookahead on other body values.
- **Letters as glyphs** (the owner's idea, 2026-10-26): the text world draws each letter as an 8 × 8 bitmap of its
  shape (a font), one patch per letter, instead of a brightness: reading text as vision. The model must then learn the
  letters' shapes too, and text and images become literally the same kind of input.

## 10. Open Questions, Each an Experiment

| # | Question | Test |
|---|---|---|
| 1 | Does uniform two-hot cross-entropy learn the cursor without the changed-pixel weight (vm-00001: plain squared error ignored it)? | frame error on the pixels that change; cursor probes |
| 2 | Does the move token's loss, attached and uniform, leave the scene intact? | patch-token probes against vm-00014's detached (0.87–0.93) and attached (below 0) |
| 3 | Does the model predict the click outcomes (food, poison, nothing)? | vm-00017's click test, from the move token's prediction of the next body |
| 4 | Does the one-step instinct eat food and avoid poison clicks? | online food and poison clicks per 1,000 steps against the policy alone |
| 5 | Does the policy learn the instinct's choices as habit? | the policy alone (instinct off) after a lifetime with it |
| 6 | Do the agent's own samples keep exploring, without babbling? | click rate and move spread over the lifetime |

## 11. What Exists and What Is New

| Part | Status |
|---|---|
| Patch tokens, Transformer, GPU attention for long windows, lifetime with parallel bodies, shared memory, continual world with food and poison, the click test | exists (vm-00010–18) |
| One value format with masks, one shared input map, slot embeddings | new |
| Fully causal next-token order (body, patches, move) | new (the current model is block-causal per step) |
| One shared output head, K-bin two-hot cross-entropy, equal weight per token | new (replaces the per-type heads and losses) |
| Full-resolution frame prediction (each patch's own 192 values) | built (task 00023) |
| Grayscale patches, a textured poison, moving dots, the default config | built (task 00024) |
| The instinct: one-step lookahead on the predicted next hunger | new |
| Acting by the model's own samples, no babbling | new |

## 12. What Changed From the Earlier Design, and Why

| Earlier (vm-00010–16) | Now | Why |
|---|---|---|
| move loss detached from the network; optional separate clip | attached; one clip | a special path; its cause (scale) is removed by the uniform loss |
| one head per token type (frame MLP + residual, sigmoid drives, Gaussian policy with hidden layer, act-token heads, unused value head) | one shared output head | per-type heads made each type a special case |
| squared error for pixels and drives (×11 changed pixels, ×(1+w) unusual drives), likelihood for moves; four hand-set weights | two-hot cross-entropy for every value; every token weighted the same | different units forced hand-set weights; squared error drowned small effects |
| the executed move fed only into the prediction heads | the move is a token in the sequence; what follows sees it | a side channel into the heads |
| separate input embedding per type | one shared input map plus slot embeddings | per-type maps; the cost is the collision noted in §4 |
| 32×32 residual targets | each patch predicts its own 192 values at full resolution | a downsampling and a residual special to frames |
| hindsight command (a label from the future in training, the current hunger when acting) | removed; the instinct acts through one-step lookahead | the command behaved differently in training and acting |
| 20% babbling outside the model | the model's own samples | a rule outside the model |
| act token (a query trained by auxiliary losses) | removed; the policy is the patch_64 → move prediction | it held contact but not the direction (vm-00016), and was a special token |
| memory gated by hunger relief and surprise | keep everything; later, the model's own surprise | relief gating was specific to hunger |

## 13. Beyond Prediction: the Research Plan (2026-11-01)

The model predicts well, in pixels, text and a camera. What it does not yet show is anything a reactive predictor cannot do: its context is 8 ticks, its long-term memory is only replayed in training and never recalled while acting, and a rule outside the network chooses its moves. Foraging hardly tests any of this, so better food numbers may say little. Further work should aim at what is missing, in this order. This is a judgment, not a result.

**What comes first since 2026-11-26 (the owner): section 15.** The world model, its dream and its memory, measured by numbers that do not depend on the model's parts. The challenges below keep their order after that.

| challenge | what is missing | the question | first step |
|---|---|---|---|
| **1. One set of weights, many worlds** | "universal" so far means the same code, not the same mind | Can one life pass through circles, text and sound and come back without having forgotten? | swap worlds within a life (the worlds exist) |
| **2. Learning from one event** | a skill takes tens of thousands of ticks | Can something seen once change behaviour 1,000 ticks later? | a place or rule shown once, needed later |
| **3. Abstraction over time** | the pyramid compresses space, nothing compresses time | Can the model predict beyond its window, at the level of events and not pixels? | a pyramid over ticks |
| **4. Where goals come from** | a hand-written rule picks moves | Can the hunger rule give way to something general, such as making what happens match what is expected? | mimicry: task 00078, vm-00068, then the scrambled keyboard |
| **5. Scale** | with log summaries the cost of a tick grows nearly in line with the world (vm-00073); quality is measured only at 64 x 64 | Does quality hold when the world grows 10× and learning stays local? | vm-00072, the big world, with log summaries |

**Where hunger stands (2026-11-02, the owner's questions, vm-00069's section "After the write-up").** Behaviour at 500k is mostly a learned habit, not a drive. The bins hide nothing: the model predicts a drop of an eighth of a bin. But hunger barely changes the aim, a model told it is full does better than one told the truth (a short frozen test, all 8 seeds), nothing links a move to a food several moves later, and aim fades beyond 2–3 moves though the whole world is in view. Food's relief is only as large as the hunger of the moment and poison's rise is fixed, so poison is the louder signal. A chain needs moves scored on what happens several moves later; urgency needs hunger to change what is done. Both belong to challenges 3 and 4.

**Hunger ahead (vm-00071).** `online.future_k = k` scores a move on the mean hunger of the next k ticks, labelled in hindsight from real futures, with no new token, table or head. At k = 4 food goes from 39.0 to 67.8 per 1k ticks, no more poison, in all six seeds, and the aim at 8–12 pixels doubles, .27 to .58. It is a wider reach and not a plan: aim still fades past about 16 pixels. k = 16 reaches a little further but all but stops seeing poison (poison +6.83 ± 1.39). The price is that the body token no longer predicts next-tick hunger, so a dream's body is wrong and self-forcing is refused. The general form, every token predicting itself k ticks ahead, would keep dreams right and is the road to challenge 3.

**A bigger world (vm-00072).** At twice the side, the same density and log summaries, K4 against K1 holds: food 42.1 against 21.7, no more poison, in all six seeds. Both eat about 60% of the small world's food because the world asks for it: the next food is 24.6 pixels away against 15.3, and even a perfect chaser loses 37%. More than half of the ticks are spent past 24 pixels, where aim is nearly gone.

**Clogged channels (vm-00074).** `online.clog = p`: each transformer gets its own damaged input, black or speckled, against clean targets, with memory and acting clean. Error under long damage is .053 to .064 against .114, and error on clean input does not move. With damage while acting, food is about twice the control's and poison a third or less. Unpredicted and not yet explained: on clean input poison falls to about a third too. Two cases of the design are not tried yet: real closed eyes, and permanent damage on the target as well. How it works: section 14.

**White noise (vm-00076).** `env.noise = q` in the world, so input, targets and memory carry it. Poison breaks first, at about q = .3; food is half gone at .5 and nothing is left between .75 and .9. Every model forages best near the level it was raised on: at .5 the model raised there keeps half of the clean lead, where the clean-raised model keeps nothing. The owner's predicted maximum did not appear in three seeds; a life at q = .1 costs nothing measurable on clean frames and makes the model robust to that noise, where 10% noise quadruples the clean-raised model's poison. Six seeds at .1 (stage 2) confirm it, and still no maximum.

**Input noise, clean targets (vm-00077).** `online.noise_in = q`: the same noise on the model's input only, fresh at each update, with the world, memory and targets clean. The noise in the targets was what did the harm: at .5 the model forages more than twice as well as the one with noise in the world (food 119 against 47, poison 3.1 against 17.7), and better in the noise than the clean-raised model on clean frames (77). Lived food rises from 73.5 (q = 0) to 91.6 (.1) and 116.6 (.5), the first half of the owner's predicted maximum; where it turns down is not yet measured. Each model is still best at its own level: the .5 model takes twice the clean-raised model's poison on clean frames.

**Outage (vm-00078).** `online.off = q`: each transformer off at random q of the time, no forward pass, no move, no update, and no catching up: its ring skips the ticks it missed (ages stay in ticks) and its training masks the steps it missed. With 16 transformers a quarter off for a whole life cost nothing (food 114.6 against 114.9), and frozen with half off food fell by 2%: each transformer holds the coarse summaries of the whole view and can nearly steer alone. Unplanned: 16 transformers forage 1.64 times as well as 4 quarters, with about twice the poison. With the default 4 transformers (vm-00079) an outage costs mildly: half off at test a tenth of the food, half off for a life a quarter; a quadrant alone still keeps .86 of the team's food. Outages lower poison, as damage did.

**Delayed copies (vm-00080, the owner).** `env.delays`: the frame is four copies of the view, now and 1 to 16 ticks ago, each with its own 4 transformers, all trained to output the present. The delayed transformers predict the present nearly as well as those that see it (16 ticks back: error .039 against .236 for their stale input), perhaps by reading it from the shared coarse summaries rather than by carrying the past. Foraging did not change, lived or frozen; DX may learn faster early (+21.8 ± 20.4 at 10–20k, a hint). Blanking the delayed quarters measures blinded voters, not memory: blanking D0's present copies costs more.

**Hidden food (vm-00081).** `env.food_show = v`: the food drawn only in its first v frames. Hidden from birth, the agent never learns to forage, even at 16 frames, where forgetting costs a walker nothing: food stays at the blind walker's level. A random mover eats a still-visible food in only 15% of its meals, so the food's image never gets tied to eating. Memory must be tested in an agent that already forages.

**Food that hides gradually (vm-00083).** `online.env_sched` changes a world setting at given ticks of the life (the world lists which: `RUNTIME`). With the food seen for 20k ticks, then hidden after fewer and fewer frames (the owner's suggestion), foraging under hiding rises from the blind walker's 20 to 30–35 per 1k; a jump to 4 frames ends as well as the gradual schedule. But once the food hides, foraging stops improving, and no model aims at a just-vanished food more than at one long gone: no memory. A likely reason: the target is the next frames, where the hidden food is not drawn, so nothing asks the model to keep its place. Raised with hiding, a model forages under hiding at nearly twice the food of one raised in sight, with a fifth to a tenth of its poison.

**Context length (vm-00082).** One transformer over the whole world at ctx 8 to 32: no difference in food (all 16–25 per 1k, against 70 for 4 quarter transformers), more poison at 32, no memory at any length. The split of the view is worth far more than the context.

**Model size (vm-00084).** The same one transformer at ctx 8, deeper (4 and 8 layers) or wider (d_model 256 and 512, up to 8.8 times the parameters). Width lowers every prediction's error (move cross-entropy six-fold) but not foraging, and the widest eats about twice the poison. Eight layers forage about 40% better than two in all six seeds (29 against 21 food per 1k; not a pre-set reading); four do not. No size makes a chain of moves or remembers a vanished food: the 4-tick label, not the capacity, sets the reach.

**A bootstrapped value (vm-00085).** K4's label with a tail: 4 real ticks, then γ⁴ times the model's own predicted label of the move taken 4 ticks later (`online.value_gamma`). At γ 0.9 the agent aims further (12–24 px, all six seeds) and walks more steadily, with +17 food per 1k (5 of 6 seeds, not significant) and no chain of moves: its gain over K4 matches the gain of its gait. The value is optimistic, 30–55% below the hunger that follows (K4's label: 14–25%), because the tail is the winner's estimate, a minimum over candidates and transformers, fed back. At γ 0.97 the 4 real ticks carry 11.5% of the label, the candidates' scores collapse (median spread 0 in two seeds) and food falls back to K4's. Next: 8 layers per transformer (vm-00086), then the mean of the four as the tail, refreshed on replay (phase 2).

**Depth with four quadrants (vm-00086).** Each of the four transformers at 8 layers (2.16M parameters each, against 0.97M): with K4's label every measure improves, poison and move CE in all six seeds, and food +24 per 1k (not beyond its interval with six seeds). K4D8 aims as far as V90 did at 2 layers. vm-00085's value at 8 layers stays about 43% optimistic and its candidates' scores collapse (spread 0 in two seeds); it adds nothing over K4D8.

**A fresh, shared tail (vm-00087).** `online.value_refresh`: before every update, each transformer predicts, without gradient, the label of the move actually made n ticks later in every replayed window; their mean is the tail. Long-term memory keeps the n steps past each chunk, and its real parts and tail weights instead of fixed labels. This removes the optimism: abs bias .0043 against V90's .0127 (all six seeds), about −20% of the realized label like K4. The agent aims further than K4, learns faster early and touches less poison than V90, but eats no more by more than the noise of six seeds, and builds no chain of moves. About 11% slower per tick.

**The fresh value at eight layers (vm-00088).** V90RD8 (`online.value_refresh = 1`, `model.n_layer = 8`) against K4D8 over twelve seeds, each seed pair on one card. The fresh tail stays calibrated at depth (about −26% of the realized label, like K4D8's −25%; the stored tail at 8 layers was −43% and its candidates collapsed), and the agent aims further, but it eats no more: +4.2 ± 12.4 food per 1k, poison equal, no chain of moves. K4D8, 89.1 ± 8.2 food over 12 seeds, is the reference. The value is right but its candidates differ by about .001, so the next step is the label's scale.

**The instinct's tolerance (vm-00089).** The instinct keeps the model's first sampled move unless another candidate's predicted label is lower by more than `online.instinct_tol`. Lowered from 0.005 (set in task 00023 without a measurement) to 0.002, at 8 layers and 12 seeds: K4D8 eats 137.3 ± 15.8 food per 1k against 89.1 (+48 ± 21, 11 of 12 seeds), the fresh value 129.3 against 93.3, poison no higher in either. The gain is in seeing (lead over a blind walk with a perfect grab +104 against +65) and grows with learning. A calm agent's predicted drop for a food move one step away is .001–.007, mostly below 0.005, so the old tolerance silenced most food moves. The value gains no more than K4 (−8 ± 17 at 0.002), with a little less poison.

**The value in the big world (vm-00090).** vm-00089's K4D8T and V90RD8T moved unchanged into `configs/U_big.json` (128 x 128, 4 foods, half the time the next food beyond 24 px), four quarter transformers, 6 seeds. There the value pays for the first time: 79.2 food per 1k against K4's 56.4 (+22.9 ± 10.6, 6 of 6 seeds), poison a little lower, still rising at 60k. The gain is aim at far food (past 24 px .240 against .092), which K4's 4-tick label barely ranks. Up close the value still lets food go (eaten when in reach .63 against .85): its food-move drops (.001–.003) often fall inside the tolerance. K4 at 8 layers and 0.002 beats vm-00072's 2-layer K4 at 0.005 by 14, with about one more poison. The value goes forward into a world larger than the view.

**A world larger than the view (vm-00091).** `env.view = 64`: the frame is the 64 x 64 center of the egocentric frame of a 128 x 128 world with 2 foods (`configs/U_view.json`), so food is out of sight 40–50% of the time; the model is the small world's (`img` 64). Only the frame changes. The value pays more here than with the whole world in view: VW 47.6 food per 1k against K4's 21.2 (+26.4 ± 5.9, 12 of 12 seeds), less poison in every seed, still rising at 60k. K4's jittery gait finds little once food leaves the window. Memory of food that left the view lasts as long as the 8-tick context: within it the agent turns away from that food less than chance would (+.062 above a blind baseline for VW, once ticks right after a meal are left out; counting them doubled the figure), and beyond it nothing. A seeing walker eats 96, one that sees the whole world 137: the room for memory and search.

**Two worlds, one set of weights (vm-00117, the first step of challenge 1).** The default agent's weights from a 60k-tick life in one world start a life in the other: the food world and Breakout stage 1, twelve seeds, memory and optimizer new, so the old world is never replayed. Transfer is one-sided: a food-world past helps in Breakout (+.145 ± .031 hit share at 10–30k, .5 reached about 15k ticks earlier in every seed), a Breakout past hurts in the food world (−29.1 ± 3.0 food per 1k at 10–30k, about 30k ticks behind). With learning off the old world's play is at an untrained model's level after 10k ticks of the new one, in both directions, while part of the old world's frame is still predicted. Coming back for 30k ticks, the food world is relearned no faster than a new model learns it but far faster than by an agent with a Breakout past only (+22.7 ± 3.4 food per 1k), and Breakout as fast as a food-world agent that never played it learns it. So the weights do not hold two worlds without help, and what a world leaves behind is not what a frozen test of its play shows. By the rule set beforehand the follow-up is rehearsal (one process, one memory across both worlds), then the flexible layer.

**Log summaries (vm-00073, the default since 2026-11-02, the owner).** `model.band_win = 1`: a transformer reads a summary only within 1 cell of itself at that level, sharp near and coarse far. With transformers of a fixed size that is O(log N) summaries each. Quadrupling the area and the transformers costs 5.2 and 5.7 times per tick, against 10.5 and 26 with every summary. At 64 x 64 no loss could be seen in food, poison, reach or hunger, a mild test (7 of 21 summaries) with wide intervals. Not measured yet: quality at 128 and above, and with 16 or 64 transformers.

**Tests.** A ladder of tasks a reactive agent provably cannot solve, each with a blind control: the delayed cue (`env.cue`), then a rule that changes silently in mid-life, a place visited once and needed later, a two-step errand.

**Abstraction lives in the weights** (the owner). There is no separate store for it: what the model knows about time is in its weights, shaped by the error it reduces. The limit is the error, not the place. Next-tick prediction rewards what changes by the next tick, and an event that matters 100 ticks later sends no gradient across a window of 8. Predicting several steps ahead widens this (self-forcing does, to 3 steps), but far pixels are unpredictable and blur. So a time pyramid is not an alternative to weights: it gives them a target at a longer scale, as a summary token gives one in space.

**Length of a life.** At about 100 ms of lived time per tick (an assumption), 60k ticks is 100 minutes old. Some abilities may need far more experience. A 10M-tick life is about 35 hours alone on the 4090 with the default model, so it should be tried. Small models can mislead both ways: an idea may look dead at 1M parameters and live at scale, and a neat mechanism may not survive growth.

**A baby's training** (the owner). A child who is never taught does not learn to speak. So grow the model with an outside trainer, without reinforcement: the trainer's words and answers are only more input, and prediction does the learning. Social teaching is not reward. Steps: a scripted trainer that names what the model is looking at (pixels and text in one world), then one that answers what the model says, later perhaps a real language model as the trainer. It meets challenge 1 (several kinds of input in one life) and challenge 4 (speaking, with the owner's point that input and output are different channels: task 00077).

**Reflection is generation read back** (the owner). A language model's reasoning is one generator whose output returns as its input: a thought, then a thought about it. Dreaming into the future is the same operation, and so is saying a word out loud and hearing it. So reflection needs no new part, only the loop we already have. It can be tested: fill a gap, read the result back with what followed, fill it again, and see whether the second pass is better than the first. A small model may gain nothing from rereading: in a language model this skill was learned from a great deal of human reasoning.

**What to memorize** (the owner). Grow the model until it understands what matters, then let it choose what to keep, by surprise and by its own judgment of whether something is worth keeping. Surprise alone is not enough: noise stays surprising for ever, and our world has moving dots that should test this. Candidates for the judgment, none of them a label: **learning progress** (keep what lowers future error, not what is merely high in error), whether replaying a chunk actually helped later prediction, and, once there is a trainer, what the trainer responds to. Learning also slows on what is already predicted (arm S of vm-00068).

**Three memories** (the owner, 2026-11-03). The context is short-term memory and the weights long-term memory, with two refinements.

| | Context | Replay memory | Weights |
|---|---|---|---|
| Like | working memory | episodic memory, the hippocampus | knowledge and skills |
| Holds | the last ctx ticks, exactly | the life's steps in ctx-tick chunks, exactly | what is generally true |
| Written | every tick | every chunk, by the gate | slowly, by gradient steps |
| Read while acting | yes | no | yes, implicitly |

- **The weights hold what is repeated and stays true, specific or general.** A language model's weights hold a great many specific facts, learned because they recur in its data and stay true; facts seen once are learned poorly. What weights hold badly is the one-off and short-lived: "the food was there 50 ticks ago" is seen for a few ticks and false soon after, and the next food would overwrite it. So where this food is now is a job for the context or a fast store, which is why hidden food (vm-00081) tests working memory. (The owner's correction: a first version said the weights hold kinds, not events.)
- **The replay memory is a store that cannot be recalled.** It holds every episode exactly, but only trains the weights, like consolidation in sleep (the complementary learning systems of McClelland, McNaughton and O'Reilly, 1995). What is missing is recall: bringing a relevant past chunk back into the context while acting.
- **Online learning blurs the line.** A gradient step every tick on the newest window lets a recent event leave a trace in the weights within ticks. That is why a frozen checkpoint understates the living agent (vm-00005), and the weights may carry a little memory past the context. A test: hidden food lived against frozen.
- **Ways to lengthen the short-term memory:** a longer context (vm-00082); past steps at logarithmic spacing, recent ones dense and old ones sparse, with ages in buckets, exact when recent and coarse when old; delayed copies of the view (vm-00080).

**Two layers of weights** (the owner, 2026-11-03). A fundamental layer and a flexible one on top, the model using their sum. The flexible layer learns fast and aggressively, and is thrown out or decays, so the fundamental model is never damaged. The fundamental layer learns by its own method, from the moments chosen as most important.
- **Its lineage:** fast weights on slow ones (Hinton and Plaut, 1987; Ba, Hinton and others, 2016), a low-rank adapter on a frozen base (LoRA), and protection of important weights (elastic weight consolidation). In the brain's terms: the flexible layer is the fast hippocampal trace, the fundamental one the slow cortex, and the choice of what to consolidate is sleep.
- **The simplest form:** W = S + F. Every update trains F, at a high learning rate. Each tick F decays by a factor λ toward 0 (λ = .99 is a half-life of about 70 ticks), and a share η of it moves into S: consolidation by accumulated gradient. With η = 0 the fundamental layer is fixed and the flexible one is a pure short-lived memory. A few lines on the GPU's parameter buffers, no change to the model.
- **The fuller form, the owner's second half:** S learns only from chosen material, at a low rate. The gate already exists: chunks stored by relief or surprise (`online.store_relief`, `online.store_surprise`). In a separate "sleep" pass, S is trained on them alone.
- **What it could give:**
  - A memory between the context and the weights: F, trained every tick, may hold "the food is over there" for tens of ticks (hidden food, vm-00081).
  - Aggressive learning without drift: a higher learning rate in F alone.
  - Adaptation that does not erase: after a change in the world, F adapts and S keeps the old.
- **The risks:**
  - If F and S see the same gradient, F takes up the error first and S learns less. η and the learning rates set the split.
  - Adam's moments would be F's, so S's steps need their own scale.
  - What decays may never be consolidated: a lesson learned and forgotten within the half-life is lost.
- **Tests:**
  - Hidden food lived, with and without F.
  - A higher learning rate with and without F: does F let it be raised without collapse?
  - A world that changes mid-life and changes back, for example food and poison swapping looks (the cue world's `swap`): how fast does each adapt, and how much of the first world is kept?

**The value and the flexible layer are one idea in two directions** (the owner, 2026-11-04, after the value of vm-00085, task 00096).
- **The same math:** both are exponential weightings with a time scale of about 1 / (1 − rate).

  | | Value (γ) | Flexible layer (λ) |
  |---|---|---|
  | Formula | V_t = (1 − γ) Σ γ^i h_{t+i} | F_t = Σ λ^k Δ_{t−k} |
  | Weighs | the future seen from now | the past seen from now |
  | What fades | how much a distant outcome counts in a decision | how much a past lesson still shapes the weights |
  | What it is | anticipation | memory |
  | Time scale | γ .97: about 33 ticks | λ .99: about 100 ticks (half-life 70) |

- **The bridge, eligibility traces** (TD(λ)'s backward view):
  - every recently active weight keeps a trace that decays each tick, as F does;
  - when a surprise arrives (hunger lower or higher than the value predicted), every weight is changed in proportion to its trace, so the last few dozen ticks share the credit, the recent ones more;
  - Sutton showed this gives the same result as the forward λ-return. Looking ahead with a discount and keeping a decaying trace of the past are two views of one computation.
- **The brain's version:**
  - a synapse that was just active carries a tag that decays over seconds to minutes;
  - the change becomes lasting only if a neuromodulator, dopamine as a reward-prediction error, arrives while the tag is alive;
  - this is synaptic tagging and capture (Frey and Morris, 1997), called three-factor learning.
- **What it suggests for W = S + F:**
  - F is the trace: trained fast every tick, decaying by λ, as above.
  - Consolidation is driven by the value's surprise. In place of a constant share η moving into S every tick, F moves into S in proportion to the TD error, the gap between what the value predicted and what followed.
  - When something goes better or worse than expected, the recent trace is written into the fundamental layer. Routine leaves S alone and F simply fades.
  - This answers the risk above that what decays may never be consolidated: the lessons that mattered are the ones that are kept.
- **On hidden food the two cover each other:**
  - the value gives a reason to keep heading somewhere after the food vanishes, since food beyond 4 ticks now counts;
  - F, or the context, has to hold where it was.
  - vm-00081 and vm-00083 had neither. If vm-00085's value does not bring pursuit of hidden food, the missing part is the memory, and F is the next test.
- **The order:**
  1. vm-00085: does a value work at all?
  2. F with a fixed η: the simple two-layer form, on hidden food and in a world that changes mid-life.
  3. η driven by the value's TD error: lasting memory from consolidation that the value gates.

**TD on the whole frame: a discounted future frame** (the owner, 2026-11-04; an idea to explore later, after vm-00085).
- **The idea:** bootstrap every token, not only hunger. The target of a step is (1 − λ) × the real next token + λ × the model's own discounted prediction one step later.
  - The (1 − λ) keeps the target in 0–1; without it the values grow to 1 / (1 − λ) times the range.
  - With two-hot bins the natural target is a mixture of distributions: (1 − λ) × the real token's two-hot + λ × the predicted distribution (distributional TD, as C51). Each value is then predicted as its distribution at a random future time about 1 / (1 − λ) ticks ahead.
- **Its lineage:** the successor representation (Dayan, 1993), successor features (Barreto and others, 2017), γ-models (Janner and others, 2020), and many predictions at many time scales in one network, Horde (Sutton and others, 2011). The value is the special case on one channel, hunger, so vm-00085 is its cheapest feasibility test.
- **What each token would come to predict:**

  | Token | One-step target (now) | Discounted target (λ about .9) |
  |---|---|---|
  | hunger | the next hunger | the value (vm-00085's label) |
  | move | the next move | the mean direction of the moves ahead: where the agent is heading |
  | patches, egocentric | the next view | where things drift in view: food sliding to the centre (soon eaten), food fading (eaten or respawned) |
  | static background | unchanged | unchanged |

- **The estimate, as a replacement for the one-step frame: mostly harm.**
  - The world model is lost: no next frame, only a time-blurred mean.
  - The instinct's lookahead with H > 1, self-forcing and dreams all break, and patch cross-entropy stops being comparable.
  - Imagined frames turn to ghosts: a pixel's most likely value at a random future time is mostly background.
  - Foraging with H = 1 may not drop much, since that instinct reads only the predicted hunger. But the core of the universal model is given up.
- **The estimate, as an addition beside the one-step frame: a plausible modest help.**
  - Predicting further ahead as an auxiliary target tends to speed up RL (CPC; SPR on Atari 100k; successor features). The features would have to carry what a moment leads to, not only what comes next, which could help the value and the chain of moves.
  - Jumpy imagination, the bigger prize: a γ-model can be sampled, one sample a plausible state about 10 ticks ahead in one step. Planning far without rolling forward tick by tick, the weak point of every pixel world model.
- **The risks:**
  - The prediction is of the future under the current habits, so it moves as the agent learns.
  - It learns slowly at high λ: at λ .97 the real frame is 3% of the target, and each update moves information about one tick.
  - Bootstrapping thousands of pixel values from one's own predictions is where TD drifts (function approximation, bootstrapping and replay together). The real frame anchors it, weakly at high λ.
  - Pixels drawn each from its own distribution are noise, not a frame. A true γ-model needs coherent samples.
  - Cost:
    - Soft mixture targets need a change to the CUDA loss kernel.
    - The bootstrap needs the model's predictions one step later, from an extra forward pass (about +50%) or from stale predictions stored in memory.
- **Related here:** the column project's multi-timescale cells (`column/00014-multiscale-temporal`). No single decay captures both fast and slow patterns, but fast and slow cells together do. Here that means predicting at several λ at once: 0 (the next frame, as now), .9 and .97.
- **The order, if vm-00085's value holds:**
  1. Keep the one-step frame and add one discounted prediction (λ .9) beside it, as an auxiliary target. Read the value's accuracy, the chain of moves and lived food against vm-00085.
  2. Several λ at once.
  3. Sampling the discounted prediction for jumpy lookahead in the instinct.

**Learning while off** (the owner, 2026-11-03). Turn the outage around: a transformer taken out of acting is the one that learns. Pick one at random, stop its inference, train it for a few ticks, several updates in a row from memory, and turn it back on.
- **The ground:** with 16 transformers an outage of a quarter cost nothing (vm-00078), and with 4 a tenth of the food at half off (vm-00079).
- **What it changes:**
  - Acting and learning separate in time. A tick's acting costs only the live transformers' forward passes, so its latency drops; the updates go where the acting is not.
  - A transformer learns in bursts, not one step a tick.
  - The ones acting may not learn at all, or less.
- **An analogy:** dolphins and some birds sleep with one half of the brain at a time.
- **To measure:** lived food against the plain outage (off = no learning) and all on, at the same updates per tick in total; ticks per second.
- **The risks:**
  - A transformer coming back has changed more at once than it would have tick by tick, and the others act beside a changed neighbour.
  - Bursts on old memory may lag the world as it is now.

**Acting and learning on different GPUs** (the owner, 2026-11-03). One GPU runs only the forward passes of a life. Others train copies of its transformers on the memory it sends, and send updated weights back, transformer by transformer.
- **The lineage:** actor–learner systems in reinforcement learning (IMPALA, Ape-X, SEED RL), and today's LLM training with separate inference engines and trainers that sync weights.
- **Why it fits here:**
  - The update is about half of a tick: 6 of 13 ms with 4 transformers alone on the 4090, 19 of 35 with 16. So acting alone could run about twice as fast, and the learner could use larger batches.
  - A transformer's weights are about 1M numbers, 4 MB: a sync costs almost nothing.
  - A transformer can be off while its new weights load, which the outage showed the body tolerates.
- **The costs:**
  - The acting weights lag the learner's by a few updates. That matters less for prediction than for a policy trained on its own returns, but it should be measured: lag against food.
  - Memory has to stream from the actor to the learner.
  - Today's MPS setup already fills both GPUs with many lives, so the gain is for one large or long life, not for many small ones.
- **A first step on one machine:** the learner on the 3090 and the actor on the 4090, one life with 16 transformers, synced every N updates. Measure ticks per second and food against the same life on one GPU.

**The white ceiling and white noise** (the owner). A child who looks at a blank ceiling, where nothing happens, learns less than one who watches a world with physics in action. Noise is the same problem from the other end of the range: nothing in it can be learned. Infants themselves look longest at things of middle complexity, and away from what is too simple or too complex (Kidd, Piantadosi and Aslin, 2012). Both should lower what a model learns, and it should turn its learning down on both. Learning progress treats them as one case: on a ceiling error stays low and on noise it stays high, and in neither does it fall. To test: raise one model in an empty world, one in noise and one in the structured world, then move all three to the structured world and compare how well each predicts and how fast it catches up. A second arm lets the model choose: does it look away from either? White noise is uncommon in the real world, as the owner notes, but what a model cannot yet predict looks like noise to it, so early on much of a real world may too; speech does to a newborn. A world can be mixed with noise in stages to find where learning stops.

**Energy as the common measure** (the owner). Behaviour should be tied to energy: reducing consumption is a goal. The example: a transformer that adds nothing should do less. If it predicts too well, it works every other tick. If it does too much while others slacken, it gets tired, so that they take over. To test later, among the pieces of one body:
- **Rest:** a piece that predicts well skips ticks. The saving is measured in forward passes and updates per tick, against what prediction and foraging lose.
- **Fatigue:** a piece that wins too often is held back for a while. This may also answer the collapse to a single winner seen in the column work (ts-00025).
- **The risks:** a resting piece must still notice when its region changes, so it needs a cheap alarm, for example from the summaries it already reads. And lowest energy alone has a trivial answer, to switch everything off (the silence trap of vm-00068's design, again), so energy has to be spent to stay alive and to predict.
- **One currency:** the body's hunger is already an energy budget. If computing drew on it, thinking would make the model hungry, and saving compute would need no new rule beside the instinct.

**Imagery, and what aphantasia says about it** (the owner, 2026-11-01). Most people can recreate images, sounds and smells from memory, and this changes perception. In binocular rivalry each eye gets a different pattern, and imagining one beforehand makes it more likely to win; in aphantasia, the absence of imagery, this priming mostly disappears (Keogh and Pearson, 2018). A caution comes with it: people with aphantasia reason, plan and learn without pictures, so conscious imagery is not essential to intelligence. Thinking may run at a more abstract level, and predicting every pixel may not be what matters.

**Expectation passed between pieces** (the owner). Today pieces share only summaries of the real frame, so no piece hears what another one expects. To try: feed a piece's predicted summaries to the others, so that expectation travels as well as sight. The thought half of vm-00056 is a crude form, where predictions return as input. **An imagery score** can copy the human test: show an ambiguous frame with two patterns overlapped, prime the model with one, and measure how far its prediction leans that way, against no priming and against priming with the other.

**Exercises across senses** (the owner). Speech should be able to recreate an image, and an image a description, which should help with learning to speak. It needs no new mechanism: it is vm-00068's gap again, with a word missing and the model filling it in, now from another sense. It also gives speech a reason: vm-00068's model only continues text, while this one says a particular word because of what it sees. That is naming, how children begin. It must cross real senses (the owner): a caption drawn in the frame is still vision, and it goes when the eyes close, so restoring it from the picture is restoring vision from vision. The smallest real version (the owner: use the two worlds we have, visual and text): text as a separate sense beside vision, not drawn into the picture: a frame of two parts (`model.img_w`), a view and a text strip with its own pieces, joined only by the summaries. Letters are grey levels as in the text world, so the universal model needs no change; a small alphabet of up to about 30 letters keeps the view's 32 bins, as a full 65 needs more. A scripted teacher writes what is near ("food left", "poison near"). The world then drops each sense by itself: the text stops while the thing stays in view, or the eyes close while the text goes on, for longer than the context (the torus is the size of the view, so nothing can leave it). Built as task 00081, vm-00070. Score how well the hidden view is restored from the sound and the silent sound from the view, against a model with that other sense cut. Within a frame earlier slots predict later ones, and the scene barely changes between ticks, so each direction is taught only while the other sense is absent. This is the first rung of the baby trainer above, and sound (task 00077) and the mouth can take the strip's place later. Do this one first: the model needs no change. First result (vm-00070): words came from the picture, and words steered the body with the eyes closed, through the summaries, for the view piece too. No picture measurably came from words: what they gave reached action, not imagery. An exercise that asks for the picture itself is the open test.

## 14. How Damage Works (tasks 00085, 00086)

The owner's idea: damage what a transformer receives, score it against the truth, and the system as a whole learns to restore what does not arrive. Each transformer has its own imperfections, so the four do not share one bad picture.

### The three cases

| Case | Input | Target | Lasts | Built? |
|---|---|---|---|---|
| Temporary damage, clogged channels | damaged, different per transformer | clean | one step, or a whole window | **yes** |
| Closed eyes | blank | blank, the frame itself is blank | while closed | no: a real event in the world, nothing to restore |
| Permanent damage, a blind spot | no signal | no signal | the whole life | no: it would test tracking food through the gap |

Only the first has a clean truth to train against, so only the first is a restoration task. Black means "missing": there is no separate flag.

### One training update

1. **The windows.** Memory gives 8 windows of 8 steps, the newest and 7 replayed, all clean. Every transformer trains on the same windows.
2. **A copy per transformer.** For each transformer in turn, `clog_frames` copies the windows and damages the copy with its own draw. With 4 transformers there are 4 different damaged copies. They are drawn again at every update, so a chunk of memory comes back with different damage each time it is replayed.
3. **Which patches.** The choice is made per 8 x 8 patch, over the whole frame, including the quarters a transformer does not own. About p of the patches of each step are hit: half of that is **long**, the same patches in all 8 steps, and half is **brief**, one step each, drawn step by step. `brief_rate` allows for the two overlapping, so the share comes out at p.
4. **What happens to a patch.** Each chosen patch is black or speckled, a coin flip per patch, held through its window. Black is all zeros. Speckle replaces about half of the patch's pixels with random brightness. Pixels are never hit one at a time.
5. **Input tokens.** From the transformer's damaged copy: its patch tokens from its own quarter only, and its summary tokens averaged from the same copy, level by level. So damage in another quarter reaches it only through summaries, thinned by the averaging. Body and move tokens are not damaged.
6. **Targets.** From the one clean frame, patches and summaries alike, for all four transformers. The loss is the usual one, and nothing tells the model which patches were hit.

### While acting

`online.clog` alone damages training only. Acting and memory are clean, and damage is practice. `online.clog_act = 1` (vm-00075, the owner) makes it part of life:

| | `clog` | `clog` and `clog_act` |
|---|---|---|
| Acting during a life | clean | **damaged, each transformer its own** |
| A transformer's ring, its context | clean | **damaged** |
| The world, food and hunger | clean | clean |
| Memory | clean | clean |
| Training input | fresh damage | fresh damage |
| Training targets | clean | clean |

Acting works tick by tick, so it uses `ClogStream`: the long patches and the kind of each patch are drawn every 16 ticks, all at once, and the brief ones every tick. It has the same p as training, and its own generator per transformer.

Memory stays clean because the targets come from it. Storing what each transformer saw as well would cost five copies of each frame and replay the same damage each time. So the damage seen while choosing a move does not match the damage drawn when that moment is replayed: memory records what happened, not how it looked.

### Measuring it

- `eval_clog.py score`: acts on clean, and shows the same window clean, with brief damage and with long damage. Predictions of the chosen patches are scored against the clean frame, on all pixels and on those holding something, beside copying the last frame.
- `eval_hunger.py chain --clog .3`: each transformer acts on its own damaged view, on any run, including one that never trained on damage.
- `clog_video.py`: the world, what each transformer gets in its own quarter, and what they predict, with the same damage for each run.

### What it has shown

vm-00074, against K4: error under long damage .064 (10%) and .053 (30%) against .114, clean error unchanged. With 30% damage while acting, food 92.7 and 77.7 against 45.2, poison 4.1 and 1.8 against 13.2. On clean input poison falls to about a third, which nothing predicted and nothing yet explains. vm-00075, damage while acting too: no cost could be measured. Lived food over the last 20k is 93 and 97, the final models are level with or above vm-00074's, and clean poison stays at about a third to two fifths of the control's. The predicted early cost did not appear.

### Where it lives

`online.py`: `clog_masks`, `brief_rate`, `damage`, `clog_frames`, `ClogStream`. `lifetime.py`: `damaged` hands each transformer's copy to `update_rollout(inputs=...)`, and `views` hold the acting streams. `tests/test_clog.py`.

## 15. Next Steps: the World Model First (2026-11-26)

**The decision (the owner, 2026-11-26).** Improve the world model, its dream and its memory before concentrating on anything else. The remaining arms of the acting rule (task 00123) and rehearsal for two worlds (vm-00117's follow-up) wait. This is the order of section 1, prediction before behaviour: since vm-00085 most experiments worked on the label and the move, and the last three arms of the acting rule closed negative (vm-00114, vm-00115, vm-00118).

- **The world model:** the prediction of the next tick: the frame, the body, and what a move changes.
- **The dream:** the model fed its own predictions. Its score is noise at 4 ticks (vm-00114; that dream was decoded with the expected value, under which the ball is gone by the fourth tick: the first reference table, below). Lookahead, labels from imagined choices (task 00114) and a critic trained on dreams all need a dream that holds.
- **Memory:** what the model keeps beyond its 8-tick context. Three mechanisms gave none (vm-00092 to vm-00094), judged by foraging, where the agent is still below what needs no memory: in vm-00091 a walker that chases whatever it sees and remembers nothing ate 96 food per 1k where the agent ate 48. Memory is tested in prediction first.

**Watching first (the owner, 2026-11-26).** For now the model's own movement and its decisions are left out: it observes worlds that move by themselves, and the question is only how well it predicts them. The owner's two examples, built as task 00132:
- **Moving food and poison** (`env.kind = watch`, `dev/world/watch_world.py`, `configs/W_discs.json`): the food world's discs on a 64 x 64 torus, 2 food discs at 1.5 px a tick and 2 checker poison discs at .75, with dots under them. They never overlap: two that meet are pushed apart and each one that was closing in has its velocity mirrored, so every disc keeps its speed for ever (an exchange of momentum would mix the speeds, and the two kinds would stop differing). No body is in the frame and nothing is eaten. After the first frame nothing is left to chance. A disc flies about 13 ticks (food) or 20 (poison) between bounces.
- **The court with a script** (`env.auto_lag = 6`, `configs/W_breakout.json`): Breakout stage 1 with the paddle given to a script that follows the ball as it was 6 ticks ago. Nothing in it is random, and each of its moves follows from frames inside the 8-tick context. The delay is what makes the play worth watching: the paddle trails a slanting ball, meets it off-centre and sends it off at an angle, and it returns .80 of the balls (4 ticks: 1.00, 8 ticks: .68). A tracker without a delay returns .99 even at a ninth of the paddle's speed, and its ball goes straight up one column. The score to predict is the body's hunger, as in the court the agent plays: a hit sets it to 0, a miss adds .5.
- **The model only watches** (`online.watch = 1`): the move made is the null move at every tick, whatever the model's own move prediction says; no instinct and no label. The model is the default agent's without the label.

What this sets aside for now: measure 3 (what a move does), measure 12 (the worth to a decision) and the anchor "another move". The contract keeps its moves, which are all null. The reference table needs new lives: the weights of vm-00101 and vm-00103 were raised acting, in other worlds.

**First the measures (the owner).** Before the model is changed we need numbers that say how well a world model performs. They must not depend on the model, because its parts will be swapped all the time: the tokens, the bins, the decoder, the number of transformers, the memory. A number that changes its meaning with a part cannot compare two models. Cross-entropy is such a number: it is counted in the model's own bins, so 32 bins, 256 bins and learned patch codes give values that cannot be set side by side.

**The contract.** A measure uses only what any model can give and what the world gives.
- **From the model, three calls:** `reset()` forgets what is carried (the weights stay); `observe(frame, body, move)` takes one real tick; `dream(moves, n)` returns the next ticks under those moves as frames and body values in the world's own units (grey levels, hunger), in `n` versions if the model can draw them, else its one best guess. How it decodes is its own business.
- **From the world:** recorded stretches of real life; its own state at every tick (for scoring only); copies of itself that can be stepped with other moves or other dice; and a reader that finds its things in any frame, real or dreamed (the body, the ball, a food), written once per world and checked against the world's state on real frames.
- **Never:** the loss, the bins, the tokens, attention, the label. They stay useful to debug one model, not to compare two.
- One adapter per kind of model gives the three calls. DreamerV3's world model (`dev/baselines/`) can give them too, and so can a predictor with no model at all.

**The exam.** The same recorded stretches for every model, so that two models are compared stretch by stretch: made once per world by scripted walkers and by the reference agent, with the world's state kept. There are two sets, one to work with and one opened only for a final comparison: with many swaps, the working set gets fitted by selection. Differences are paired by seed and by stretch, with the 95% interval and the seeds above, as in the write-ups.

**The anchors.** Every number is read between floors and a ceiling that need no model:
- **copy:** the last real frame, unchanged;
- **another move:** the world itself stepped with a different move, which is right about everything but what the move does;
- **other dice:** the world itself stepped with the same moves and other chance, the best possible where the world is random;
- **the world itself:** error 0.

The skill of a prediction is 1 − its error ÷ the copy's error, both summed over the exam: 0 is no better than copying, 1 is exact.

**The measures** (proposed 2026-11-26. The owner's answer was to watch first, above, and then to go on with the plan; the measures were not gone through one by one. Built the same day as `dev/wm_measures.py` for a model that watches: 1, 2, 4, 5, 6, 9, 10 and 11. Not built: 3 and 12 wait for moves, 7 for a model that gives its dream in versions, 8 for a gap. How each is counted: `tasks/00132-watching-worlds.md`. The last column names the older tools that hold a part.)

| # | Measure | Its question | How it is counted | A part is in |
|---|---|---|---|---|
| 1 | Next-frame skill | Is the next tick predicted? | Skill in grey levels over the whole frame, and by kind of thing: the body, what moves by a rule, what appears by chance, the rest | `eval_blind.py`, `eval_clog.py` |
| 2 | Event forecast | Does it know that a meal, a poison, a hit or a miss is coming? | Events are the jumps of the real body signal (the court's score); where the world has no body, its own events (a bounce of two discs), scored by the next-frame skill on the ticks around them against free flight. The predicted body signal's hits against its false alarms (area under the curve, .5 is chance), for the next tick and within h ticks of a dream; and the predicted size of the jump ÷ the real one | the click test (`analyze_hazards.py`), `analyze_lookahead.py` |
| 3 | Move effect (waits while the model only watches) | Does the prediction change with the move as the world does? | Copies of the world stepped with K moves, for 1 tick and held for 4, on pairs of moves whose real outcomes differ. Retrieval: the prediction for move i is nearer to the real outcome of move i than to any other's (chance 1 ÷ K). Size: the predicted difference between two moves ÷ the real one | `analyze_dynamics.py`, `click-real` |
| 4 | Dream curve, dream horizon | How many ticks does the dream hold? | The dream under the moves really made, 1 to 32 ticks: its error against the copy's and against the mean frame's. Horizon: the ticks until it is no better than the better of the two | `eval_dream.py` |
| 5 | Object hold | Are the things still there, and where? | The reader on dreamed and real frames, by kind of thing: the distance in px, lost, doubled. Floor: the thing kept moving as it last moved. Horizon: the ticks while the thing is within reach in half of the dreams | `eval_dream.py`, `dream_measures.py` |
| 6 | Dream realism | Is a dreamed frame a possible frame? | The share of dreamed frames with the world's counts right (one body, one ball); the distance between the grey-level histograms of dreamed and real frames; a free dream of 200 ticks on the model's own moves: when it empties | `dream_measures.py` |
| 7 | Honesty | Does it know what it does not know? | With n versions: their spread ÷ the real error (1 is honest), and the forecast chance of an event against how often it comes | `analyze_lookahead.py` |
| 8 | Memory span | How far back does it reach? | Skill on what must be remembered, by ticks since it was last in the input: what comes back into the view, a thing wholly behind a gap (`online.blind`), a meal on hidden food. Floor: the same for what was never seen. Span: the last age above that floor | `eval_hunger.py chain`, `eval_blind.py`, `eval_hidden.py` |
| 9 | Warm-up | How much of the past does it use? | From a cold start, shown the last k real ticks, k = 1 to 64: measures 1 and 2 against k | none |
| 10 | Learning | How fast does it get there, and what is kept? | Measures 1 to 8 on a life's checkpoints: the ticks to a set level; and the same on an old world after a life in another (vm-00117) | none |
| 11 | Cost | At what price? | Ticks per second alone on the 4090, card memory, parameters | every write-up |
| 12 | Worth to a decision (waits while the model only watches) | What do its errors cost a choice? | One fixed rule choosing among K moves by the dream and by copies of the world: how often the two agree, and what the difference costs | `analyze_lookahead.py` |

- **Pixel error alone must not judge a dream.** A blurred frame scores better than a sharp one with the ball 2 px off, which is counted wrong twice: where it is drawn and where it should be. So measures 5 and 6 stand beside 4.
- **What is remembered must be wholly out of the input.** For the memory span a thing counts only while no pixel of it is in the input. Ages within the 8-tick context show the window; later ages show memory.
- **The text world keeps nats per letter** (`letter_ce.py`): there a letter is the world's own unit, and any model can give each letter a probability.
- **Frozen first, lived after.** Frozen tests repeat exactly. A frozen checkpoint understates a living learner (vm-00005), so the lived form, each tick predicted before it is learned, follows once the frozen board stands.

**The board.** Six numbers per model and world, each beside its floors: next-frame skill, event forecast, move retrieval with the move held for 4 ticks, the dream's horizon by objects, the share of valid dreamed frames at 8 ticks, the memory span; and ticks per second. Since vm-00137 (2026-11-29), for the disc world also where a dreamed thing is: of the things that keep their course, the steady error of 8 dreamed ticks in px a tick, along the course (the pace) and across it (the heading), and the share held within 2 px, each beside the ruler through the last two frames (`score --parts drift`). The disc world's best so far (vm-00138, the code model with a loss on dreamed ticks and the gradient through the dream; seed 1 in two runs, seed 2 in one): the food held for 9 dreamed ticks in all three (the ruler 10), its heading off by .182, .207 and .223 px a tick (the ruler .078). A small CNN that sees (vm-00140; seed 1 twice, seed 2 once): the food held for 9, 10 and 9 ticks, the poison for 11, 10 and 11, the food's heading off by .217, .185 and .156; its frames are worse (next-frame skill .257, .262 and .340 against the code model's .582, .583 and .531). The universal model's best there (vm-00139, seeds 1 and 2, one run a life): the food held for 7 and 5 dreamed ticks (the window of 16 alone; with dreamed steps no longer), its heading off by .282 and .404 px a tick (a dreamed copy of every replayed window, 1 to 3 steps).

**The first reference table (vm-00119, 2026-11-26).** The default agent's model without the label, only watching, 12 seeds a world, 60k ticks; the working set of the exam; the reference decoder `pair`; ± is the 95% interval over the seeds.

| Number | The moving discs | Its floor or ceiling | The scripted court | Its floor or ceiling |
|---|---|---|---|---|
| Next-frame skill | .337 ± .042 (.558 on the life's own discs) | the copy 0, the world 1 | .667 ± .010 | the copy 0, the world 1 |
| Event forecast | the discs that turn are 0.39 px off at the next tick | the straight line 0.40 px | a hit .996, a miss .987 at the next tick; .939 and .913 8 ticks ahead | chance .5 |
| Dream horizon by pixels, ticks | 6.2 | of 32 | 22.7 | of 32 |
| Dream horizon by objects, ticks | food 3.0, poison 3.9 | a straight line through the last 2 frames: 10 and 13 | the ball 9.1, the paddle 22.9 | a straight line through the 8 frames of the window: 11 and 15 |
| Valid frames at 8 ticks | .095 | the world 1 | .752 | the world 1 |
| Real ticks of context that give all of the next-frame skill | 4 of 8 | | 4 of 8 | |
| Real ticks of context that give all of the dream | 4 of 8 | | 2 of 8 | |

- **The model knows what comes next; the dream is weakest in where the things are.** In the disc world a straight line through the last two frames holds a disc three times longer than the dream. In the court the ball is drawn at whole pixels and the dream holds it nearly as long as a line through all 8 frames of the window does, from the last 2 frames alone.
- **Half of the window is not used.** Four of the 8 ticks give all of the next-frame skill and of the dream, in the court's dream two. To hold the ball longer a model must first read the window it has, and then carry the ball's course over more ticks than it sees at once: a first task for a memory, with no gap needed.
- **A floor must know no more than a model can see.** The straight line through the true places, set beforehand, knows the ball's place to a fraction of a pixel; the lines through the frames as seen are the fair floors.
- **The decoder is a part that matters.** The same weights dreamed with the expected value, as the agent's instinct and vm-00114's lookahead dream, hold the ball in .234 of the dreams at tick 2 and .008 at tick 4; with `pair`, in .928 and .818; with the instinct's quick decoding and `pair` (`online.instinct_decode = pair`), in .866 and .654. The pixel error understates this in the court and ranks the blurring decoder first in the disc world. Dream with `pair`. vm-00114's lookahead dreamed with the expected value, so its negative result was read off a dream that, in these lives, has no ball by its fourth tick; its agent acted and had a label, and its weights are not these, so this is a reason to test the lookahead again with `pair`, not a result about it.
- **A life in the disc world learns its own four discs:** +.221 ± .047 in next-frame skill at home.
- **What the board should carry after this table:** the forecast 8 ticks ahead in place of the next tick's (which is at its ceiling), the discs held at tick 4 after a turn in place of the next-tick reading of bounces (too small to see), and the counts by zone beside the valid frames (an empty court is a valid frame).

**One transformer against the four (vm-00120, 2026-11-27).** The owner's step back after the first table: "it is expected that adding transformers will reduce accuracy". The same lives and measures with one transformer on the whole 64 x 64 frame (`configs/W1_discs.json`, `configs/W1_breakout.json`: the W configs without the split; 2.17M parameters against the four's 8.64M), 12 seeds a world, paired by seed with vm-00119's.

| Number | The moving discs: one | four | one − four | The scripted court: one | four | one − four |
|---|---|---|---|---|---|---|
| Next-frame skill | .322 ± .082 | .337 ± .042 | −.015 ± .043 | .759 ± .010 | .667 ± .010 | +.092 ± .010 |
| Next-frame skill on the life's own world | .689 | .558 | +.131 ± .021 | .760 | .699 | +.061 ± .041 |
| Skill at the 8th dreamed tick | .466 | .279 | +.187 ± .031 | .684 | .627 | +.057 ± .013 |
| Dream horizon by pixels, ticks | 8.5 | 6.2 | +2.3 ± 1.6 | 25.6 | 22.7 | +2.9 ± 1.3 |
| Dream horizon by objects, ticks | food 4.8, poison 5.0 | 3.0, 3.9 | +1.8 ± 0.5, +1.1 ± 0.4 | the ball 10.8, the paddle 28.4 | 9.1, 22.9 | +1.8 ± 1.0, +5.5 ± 1.2 |
| Valid frames at 8 ticks | .176 | .095 | +.081 ± .042 | .743 | .752 | −.009 ± .023 |
| Event forecast 8 ticks ahead (a hit, a miss) | | | | .900, .941 | .939, .913 | −.040 ± .035, +.028 ± .028 |

- **The split costs prediction.** One transformer is ahead in the court at the next frame and in the dream in both worlds, with a quarter of the parameters; a life alone runs 54 ticks per second against 40. The four are ahead on the forecast of a hit (−.010 ± .008 one tick ahead, −.040 ± .035 8 ticks ahead; their forecast is the mean of four).
- **Where the four lose:** in the court at the borders between the quarters (a ball that has crossed one); in the disc world everywhere: a disc that stayed inside one quarter, drawn by one transformer alone, is lost as fast. Each quarter transformer learns from a quarter of the frame and sees a thing whole only inside its quarter; the two are not separated.
- **In ticks of life** the four at 60k are where the one transformer was after about 17k ticks in the disc world's dream and after about 27k ticks to about 42k ticks in the court.
- **The one transformer learns its own four discs more by heart** (home − away in next-frame skill +.367 ± .087 against +.221 ± .047): new discs in the watched world matter more for it.
- **The dream's weakness is the same in kind:** a disc held for 4.8 to 5.0 ticks against 10 and 13 for a straight line through two frames.
- **Acting was not run.** The four were adopted because their competing moves forage better (vm-00051); when the model moves again that is to be measured again, and the picture can come from one transformer while several propose the moves.
- **How it was measured:** the part `seam` (the error within 4 px of a border between the quarters and away from it) and `wm_measures.py borders` (the things held by whether they have lain across a border so far; from the kept distances, no model). A band of pixels at one tick does not follow a thing that crossed it and moved on; the second reading does.

**Trained on its own dreamed frames (vm-00121, 2026-11-27).** The first change, by the owner's word: the one transformer with self-forcing (of the 7 replayed windows of an update, 2 get the inputs of their last 1 to 3 or 1 to 7 steps from the model's own predictions, decoded with `pair`; the targets real). Seeds 1–6 against vm-00120's lives by seed; the court's 7-step arm on seeds 1–2.

| Number | The scripted court: none | up to 3 steps | 3 steps − none | The moving discs, new discs: none | up to 3 steps | 3 steps − none | up to 7 steps | 7 steps − none |
|---|---|---|---|---|---|---|---|---|
| Next-frame skill | .757 | .766 | +.009 ± .016 | .253 | .319 | +.066 ± .071 | .190 | −.063 ± .200 |
| Skill at the 8th dreamed tick | .682 | .745 | +.063 ± .033 | .435 | .446 | +.011 ± .080 | .387 | −.049 ± .052 |
| Dream horizon by objects, ticks | the ball 10.8 | 16.2 | +5.3 ± 2.9 | food 4.5 | 4.5 | +0.0 ± 1.3 | 3.5 | −1.0 ± 1.1 |
| The thing held at tick 8 (the ball; the food) | .645 | .826 | +.181 ± .085 | .280 | .290 | +.010 ± .069 | .157 | −.123 ± .070 |
| Skill at the 8th dreamed tick on the life's own world | | | | .516 | .620 | +.104 ± .049 | .606 | +.090 ± .054 |
| Hit forecast within 16 dreamed ticks | .815 | .908 | +.093 ± .072 | | | | | |

- **It works where the life knows the things.** In the court every life and the exam have the same ball, and the dream holds it half as long again, past a straight line through the window's frames (11 ticks) and through its true places (15): a line cannot bounce. The next frame pays nothing.
- **The disc world's exam shows nothing of it,** and the life's own discs do: both arms dream them better. The exam's discs and dots are new to the life.
- **The disc world's exam measures two things at once:** how well a dream holds, and how a life that has seen four discs and eight dots deals with others. The second hides the first. On the next frame the dots are newer than the discs (skill on the dots .264 on the exam against .780 at home).
- **A dreamed disc falls behind on its course** (the part `course`, added here): without self-forcing a poison disc has gone .786 of its true way at tick 4 on own discs and .719 on new ones. The dream's error is a lag and a drift, rarely a loss. Self-forcing reduces the lag on own discs (.856).
- **Seven dreamed steps harm on new discs** (the food is not found in .357 of the dreams at tick 8); why is not settled.
- **Few seeds from here on** (the owner, 2026-11-27): a change is tried on 1 to 2 seeds an arm to see whether it works at all; many seeds wait until something is worth confirming.

**A longer life (vm-00122, 2026-11-27; a look on one seed an arm).** The owner's question: does it improve over time? The same lives for 200k ticks, with and without up to 3 dreamed steps, scored every 20k ticks on the exam and, in the disc world, on the life's own world after its end.

- **What the life knows keeps improving to the end.** The court's ball is held for 16 dreamed ticks at 200k against 9 at 60k, and for 26 against 15 with self-forcing (the dream is 32 ticks long). On its own discs the life holds the food at tick 8 in .516 and .523 of the dreams against .266 and .375, and the poison for 10 and 11 dreamed ticks, where a straight line through two frames holds it for 13.
- **What it has never seen does not.** On new discs the food held at tick 4 is .725 and .818 against .711 and .791 at 60k, and next-frame skill falls a little (−.048 and −.038). The gap between own and new discs widens from both sides: a longer life learns its scene more by heart. More ticks do not replace variety.
- **Self-forcing keeps its gain in the court** (+10 ticks of the ball's horizon at 200k, +6 at 60k): about 65k ticks with it do what 200k do without. On the life's own discs the life without it catches up slowly.
- **One life is a look.** Two runs of the same seed differ at 60k by up to 2 ticks of the ball's horizon and .06 of the food held at tick 8, and seed 1 is the disc world's best seed of vm-00121's six: that self-forcing is ahead on new discs in this seed is not evidence.

**Its own prediction mixed into every frame (vm-00123, 2026-11-27; the owner's idea; a look on one seed an arm).** The owner, after the long dream that lost its ball: noise in what the model sees, so that it learns to recover. Each pixel of every frame the model is shown comes from its own sharp one-step prediction of that frame with probability .5, from the real frame otherwise; the targets are real, and the mix is made again at every update (`online.mix`).

- **In the court it does what self-forcing does.** The ball is held for 15 dreamed ticks at 60k, against 9 and 9 without self-forcing and 15 and 17 with it; the next frame pays a little (.742 against .750 and .775).
- **In the disc world it harms.** The food is held at tick 4 in .555 of the dreams on the life's own discs against .781, and in .564 against .711 on new ones. Its prediction stays wrong at the rims and in the checker, and mixed with the real frame that scrambles what says where a disc is (my reading, not tested).
- **It does not mend a long dream.** In the free dream of 200 ticks the court life with the mix has a ball left in about one dream in eight at tick 200, the others in about one in two, and no dream serves a new ball. The mix trains the model to mend a frame of which half is given; a dream gives it none.
- **The noise is the model's own error.** Where the model predicts well it goes away: in the court 0.05% of the lent pixels are wrong at 60k. Noise that does not shrink (a random grey) and a larger share are vm-00124, next.

**What the mix is made of (vm-00124, 2026-11-27; the owner's word; a look on one seed an arm).** The same mix with .7 of the pixels from the model's prediction, and with .5 from its prediction and .2 a random grey (`online.mix_noise`).

- **Neither does better than .5, and both pay more.** The court's ball is held for 12 and 11 dreamed ticks at 60k against 15, the next frame is worse (.696 and .656 against .742), and in the disc world every mix is behind the plain life (the food held at tick 4 on own discs .555, .516 and .367 against .781).
- **Noise that is not the model's own is learnt through late.** The court life with random grey draws no ball at 20k and holds it for 11 ticks at 60k, still climbing. It does not need its grey afterwards: shown whole frames it predicts better than shown frames as it lived.
- **The long dream is not mended by noise.** Every mix loses the court's ball sooner in the free dream than the lives without one, and none serves a new ball. The noisier makes sometimes draw a ball again that was gone for 3 to 5 ticks (a look by a scratch count: twice and 4 times in 32 dreams, never at .5), while the frames before the gap are still in the window; a ball that has left the window of 8 ticks never comes back.
- **Why no ball is served: the decoding** (a scratch test on the 60k checkpoints; it corrects vm-00122's reading, which blamed the window as well). The world serves at a random column after 8 or 9 frames without a ball. Shown the real frames up to a serve, every life's expected next frame holds a band of brightness in the court's top rows worth 0.6 to 1.2 ball pixels in all, in the last two ticks before the serve and not four ticks before: it expects the serve when it is due and does not know where. `pair` draws each pixel's most probable value, which is empty at every column. A dream that is to serve must draw one of the futures the model holds possible: a sampled decoding (vm-00125, next).

**A dream that rolls dice (vm-00125, 2026-11-27; the owner's word; no new life: a look).** vm-00124 left the missing serve to the decoding. Here the dream draws: every pixel picks one of the humps of its predicted chances by their weights, raised to 1 / temperature, and takes the sharp value at that hump; where the model is sure the frame is `pair`'s.

- **It serves.** With `pair` no life serves a ball in its 32 long dreams; with dice at T 1 the five court lives serve 3 to 20 (the world 12), and a ball is in the court at tick 200 in .719 to .969 of the dreams against .000 to .500.
- **The mix and the dice do together what neither does alone.** Below T 1 only the lives that lived with a mix go on serving. Shown one pixel of a served ball they dream a ball in .84 and .86 of the cases, the plain lives in none (a scratch test): in their lives every new ball came as a fragment, with the whole ball as the target.
- **A dream with dice is a dream, not a forecast.** Against the world's own continuation it scores lower (the ball held 6 to 11 dreamed ticks against 9 to 15 at T 1; at .5 within 2 ticks of `pair`'s): it is one of the futures the model holds possible. Dice for a long dream, `pair` for the exam.
- **`pair` is not the model's likeliest value.** It ranks values by their most probable bin and so leans toward grey levels that sit on a bin: in the court the ball's white. With every pixel's likeliest value the ball is lost sooner and the next frame is predicted a little better. Where a world's greys sit on the bins decides what the sharp decoding favours.
- **Next, for the owner's word:** a life trained on frames drawn with dice (the mix or self-forcing made with the dream's decoding), so that it meets its own stray pixels and ragged balls with the real frame as the target.

**A life that never sees (vm-00126, 2026-11-28; the owner's idea; a look on one seed an arm).** The model is given a black frame at every tick and in every update and the real frame only as the target: the picture can reach it through its weights alone. Its picture of each frame is read before it learns from it.

- **It paints the scenery.** With the usual update: the court's walls and background without paddle or ball, the disc world an empty background, settled by 2,000 ticks. That is worse than repeating the last frame and worse than the mean frame (15.6 grey levels a pixel against 10.2 and 14.3 in the court).
- **Without replay the weights carry the present, where it is slow.** With the newest window only the court life paints the paddle in .980 of its pictures, a median of 2.5 px from its place; never the ball, and no disc in any life, with 10 times the learning rate either.
- **Replay wipes that out** (a paddle in .005 of the pictures): to the model a black window of long ago and one of now are the same, so every update asks for all the paddle's places at once. And frozen, the present in the weights goes stale within some hundred ticks.
- **What it says for the plan:** the weights as they are, updated once a tick and shared with replay, are no memory for moving things. vm-00094's flexible layer (fast weights of their own, kept apart from replay) is the place where this idea would have to be tried further. Given a clock for an input, the same weights do hold the life's large things (vm-00127, below).

**A clock for an input (vm-00127, 2026-11-28; the owner's idea; a look on one seed an arm).** vm-00126's lives with a clock in place of the black frame: every pixel of the frame the model is given is a counter with its own constant step (0 to 255 grey levels, back to 0 when it would be 256 or more), so the frame says what tick it is and nothing of the world. A replayed step is given the clock of its own tick. Then each life is replayed by its last weights with learning off: the clock of every tick again, and the frame painted for it.

- **With memory in its updates the life is in the weights, its large things only.** Replayed in the chunks of 8 ticks that memory holds, the court life paints the paddle within 2 px of its true place at .726 of its 60,000 ticks (the same pictures against the world 500 ticks later: .107), the disc life the food discs at .390 (.007). Old ticks are replayed best: their chunks were drawn most often (the paddle at .808 of the first 5,000 ticks, .468 of the last).
- **Not the ball.** A ball is painted in .002 of the pictures, and as expected values the pictures hold 22.3 grey levels at the ball's true place against 20.4 at another tick's (a ball is 255): its place is next to absent from the weights. It is 4 pixels of 4,096 and every pixel counts the same.
- **A tick is recalled only inside the window it was stored in.** Memory holds aligned chunks, so a tick was replayed at one step of the window only, always after the same ticks. Given the clock as the life acts (each tick with the 7 before it), only the ticks that end a chunk are recalled (.719 against .107); a tick alone only where it begins one.
- **A tick never lived is not replayed** (chance from 9 ticks after the life's end), and without memory in the updates only the last ticks are.
- **What it says for the plan:** vm-00126's reading needs a second half. Weights updated once a tick together with replay are a memory of the life, if the input says when: here about 2 to 178 draws of a chunk hold a paddle and a large disc, and none holds the ball. And such a memory answers to the window it was learnt in: a memory the model is to use while it acts must be learnt in windows that begin at any tick. The owner's word since (2026-11-28): "in next experiments we should not use tick number and attempt to restore exact clock back - we should use the clock we have at the moment of execution." As I read it, the next experiments keep no tick in memory and make no clock of a past tick again, so a memory called back by its own clock, as here, is not the way they go.

**A life that only dreams (vm-00128, 2026-11-28; the owner's idea; a look on one seed an arm).** vm-00126's lives with the model's own output in place of the black frame (`online.mix = 1`): every pixel of every frame the model is given is its own dream of that frame, made from the frames before as it was given them, so the life is one running dream; the real frame is only the target. The owner's question: does the dream come into step with the world over time?

- **It does not.** Without memory in the update the dream holds the court's paddle within 2 px of its true place in .315 and .336 of the kept pictures, the black life in .540 (a picture of another tick: .107). It does not get better over time, and it loses its paddle more and more often (none in .052 of the pictures of the first third of the life, .283 of the last).
- **The picture fed back holds the model to what it painted.** Every life paints the paddle where it was, since the world comes in only through the update, after the frame; the dream is further behind (−11.5 px against the black life's −6.8 where the real paddle went 8 px or more in 8 ticks).
- **The dream has no movement of its own.** With the last weights and learning off it stands still (34 different frames in 2,000 ticks) and goes stale as the black life's frozen picture does.
- **With memory in the update it is the scenery,** as the black life: a dream made from nothing does not say which window is meant. No ball and no disc in any life.
- **What it says for the plan:** a model's own picture is no news of the world. A dream stays with the world only by what of the world reaches it: here that is the update alone, one a tick, and it carries a slow thing a few ticks late. vm-00123's mix at .5 gave half the pixels real and its dream held the court's ball; how little of the world is enough is the next question.

**A few real pixels in the dream (vm-00129, 2026-11-28; the owner's word; a look on one seed an arm).** vm-00128's dreaming life with `online.mix` below 1: 1, 5 or 10 pixels in a hundred of every frame the model is given are real, the rest its own prediction. Its picture of a frame is its prediction from the frames before only.

- **With memory in the update the dream comes into step.** The court's paddle is held within 2 px in .927 of the kept pictures at 10 real pixels in a hundred, .826 at 5, .357 at 1, .000 with none.
- **The ball appears,** and more often as the life goes on: at 10 real pixels in a hundred it is held in .002, .065 and .217 of the pictures by thirds of the life.
- **The step is the seeing's.** With the last weights and learning off, still given its real pixels, the life with 10 holds the paddle in .972 and the ball in .287 of 2,000 more ticks. When the real pixels stop, it is lost within tens of ticks.
- **Without memory in the update the real pixels do nothing,** and even a life that sees every pixel needs some 40,000 ticks before it reads its frames (.405, .529, .937 of the pictures by thirds).
- **What it says for the plan:** a model learns to see from memory, not from the present. Updates on the newest window alone make the weights carry the present; updates on windows from all over the life make them read what they are given. And a dream needs little of the world to stay with it, if the model has learnt to read that little: a tenth of the pixels holds the paddle and begins to hold the ball.

**Fast weights for a life that never sees (vm-00130, 2026-11-28; the owner's word; a look on one seed an arm, two for the main arms).** vm-00126's black lives and vm-00128's dreaming lives with vm-00094's fast weights: W = S + F, where F takes its own step from the newest window's gradient alone and decays. The fast step is given what the model is given.

- **With the fast weights the dream comes into step with the world.** With ten times the fast step and no memory in the update the dreaming life holds the court's paddle within 2 px in .776 of the kept pictures, .928 in its last third (another court: .796); vm-00128's dream without them held it in .315. The black frame gains less (.668 against .540).
- **The disc world is painted for the first time by a model that never sees:** a food disc found near its place in .920 of the dreaming life's pictures, within 2 px in .098.
- **The size of the fast step counts, not its decay,** and ten times the usual step is about right: 30 times is worse (.645) and 100 times breaks the picture.
- **With memory in the update only a trace comes back** (the paddle held in at most .075 of the pictures). No ball in any life.
- **With learning off the dream stands still:** the fast weights carry the step, not the dream.
- **What it says for the plan:** vm-00126 had it that the weights as they are, updated once a tick and shared with replay, are no memory for moving things, and named fast weights kept apart from replay as the place to try further. Kept apart, they do carry the present: of a paddle to within 2 px, of discs roughly. But apart from replay only: with memory in the same update they do not outweigh what the slow weights answer. And the model's own picture, which was a hindrance without them (vm-00128), is a help with them: it remembers where things are, and the fast weights write the change (my reading). The two ways in for the world, the update here and a few real pixels in vm-00129, are still to be put together.

**Input tokens that learn (vm-00131, 2026-11-28; the owner's idea; a look on one seed an arm).** vm-00128's dreaming life, in which the error of the update is also passed to the input tokens: the tokens of the last 8 ticks carry an offset that takes a step against the gradient at every update, and the next frame is dreamed from the corrected tokens. Then the weights are frozen, and a true dream is made with no learning and no correction.

- **Backprop into the input tokens is a way in for the world.** In one disc life the tokens alone come to carry the present: with the weights frozen the dream holds a food disc within 2 px in .525 of the pictures and a poison disc in .647 for 2,200 ticks, as in the life; with no correction the same weights paint worse than the scenery.
- **It has to be found, and that is slow and chancy:** one disc life of seven turned within 60,000 ticks, at about 38,000.
- **Where the weights can carry the present themselves, they do.** In the court most of the step is the weights' (frozen: the paddle held in .378 of the pictures against .668 in the life's last third), unless the weights are slowed and the frame the model keeps is made again from the corrected tokens (.522).
- **The true dream does not hold.** The court's stands still within some ticks. The disc life's starts in step, leaves the world's course within 4 ticks and goes on moving shapeless patches for all 200.
- **Withholding the corrections does not teach the model to do without them** (the owner's diagnosis was that nothing teaches it): with rests the dream is worse at every tick and fades toward the scenery.
- **What it says for the plan:** the tokens are a second place, beside the fast weights of vm-00130, where a model that never sees can keep the present, and the only one so far that keeps it with the weights frozen. What they hold is rewritten at every update, so a window holds no history; vm-00132 changes that.

**Tokens corrected once (vm-00132, 2026-11-28; the owner's idea; a look on one seed an arm).** vm-00131's learnable tokens, with only one place of the window taking a step at an update: a tick's tokens are corrected once and then stay as they are, so the window is a history of once-corrected ticks and no scratchpad for the present. The disc world; lives taken up from the one life of vm-00131 whose tokens carry the present.

- **One correction does better than eight.** Corrected a tick later, with the error of the frame they are read for, the tokens bring the dream into step in nine pictures of ten with the weights frozen after 20,000 ticks (a food disc held within 2 px in .925, a poison disc in .901; every place corrected: .506 and .602).
- **The model comes to read courses from the history.** Its picture falls under copying the last real frame (12.3 against 16.8 at 300,000 ticks), and its true dream carries discs on along their course: a food disc held at dreamed tick 4 in .102, .227, .432, .614 of the dreams at 20,000, 40,000, 100,000, 300,000 ticks, where a still frame holds .045.
- **Rests fail again:** with a history in the window too, a model whose corrections are withheld learns to let its discs fade.
- **Two horizons.** The world's course is kept for some ticks. A world at all is kept for the whole dream of 200 ticks once the life is 100,000 ticks old: its things stay round discs that move (by a scratch count as compact as the world's), where a younger life's dream turns into ragged patches within about 8 ticks.
- **What it says for the plan:** a model that has never been given a pixel, with no memory in its update, now has a short dream of its world, and what lengthens it is life. The measures of section 15 can be read on it as on a model that sees: vm-00122's watching transformer, with memory in its update, holds a food disc of its own world at dreamed tick 4 in .445, .695 and .781 of the dreams at 20,000, 40,000 and 60,000 ticks; this life holds it in .614 at 300,000. Open: from an untrained model; the court; memory in the update with the tokens stored beside the frames.

**The correction predicted (vm-00133, 2026-11-29; the owner's word; no new life).** DreamerV3 teaches its dream by training the frame-free guess of the state toward the frame-corrected state. For vm-00132's life that would be a pull of the uncorrected tokens toward the corrected ones. Its premise was tested first on weights that exist: can the correction be known before the real frame arrives?

- **No: the correction is news.** From the model's own dreamed frames a predictor explains at most .018 of the offsets' variance (the 20,000-tick weights; −.003 at 300,000), and a true dream that gives itself the predicted correction is the same dream.
- **Why Dreamer needs that loss and this model does not:** Dreamer's guess cannot be trained on the truth; here the dream of a frame is trained on the real frame's pixels, so what is predictable is already in the dream.
- **The true dream's discs are too slow** (a food disc .40, .75, .89 of the true way by dreamed tick 4 at 20,000, 100,000, 300,000 ticks): the lag is in the model's own next picture, and in the life the correction makes it up with news.
- **What it says for the plan:** a dream of this model passes on pixels, and what the offsets carried (128 numbers a token) is lost with them. A state of abstract numbers that the dream itself carries forward is where a guess trained toward the corrected state has something to learn; the owner's next idea (a frame's code from a CNN, a transformer on the codes) is that.

**A transformer on frame codes (vm-00134, 2026-11-29; the owner's idea; a PyTorch model beside the universal one; a look on one seed an arm).** A CNN takes each frame to a code of abstract numbers and paints it back; a causal transformer sees only the codes, predicts the next one, and dreams from its own codes, never from a painted frame.

- **It works, and its dream is longer.** With a token a cell of the code's grid it is level with the one transformer on patches at the next frame (the court: .783 against .775) and ahead in the dream: the ball held in most dreams for 12 ticks against 9, the dream above copy for all 32 ticks, and long dreams that serve new balls.
- **The dream in codes keeps its pace** (the court's ball .975 of its true way by tick 8 against .924): what vm-00133 found missing in a dream that passes on pixels.
- **It meets new things better at the next frame** (new discs: .529 against .355); in the disc world's dream the two are about level.
- **It is not exact:** in the court fewer frames are exactly valid (.648 against .723 at dreamed tick 8; the paddle's pixels, not the ball's) and the long dream makes balls where none is served (56 in 32 dreams against 9); in the disc world its dreamed discs fade (the bright pixels of a frame from 690 to 575 in 32 dreamed ticks, the world 695; the token model's grow to 802).
- **One description a frame as one token** learns the court and the disc world only poorly (its dream holds the food at tick 4 in .164 of the dreams against .695 with a token a cell; a smaller code or a wider predictor does not mend it). My reading: a thing that moves from one cell to the next is a matter between two tokens, which is what attention does.
- **What it says for the plan:** the measures of this section were built to compare models of any kind, and this is the first of another kind on them. A state of abstract numbers that the dream carries forward buys pace and length; the token model's bins buy exactness. Not an equal budget (twice the parameters, 32 frames a window against 8). How the universal model gets such a state without a CNN is the open question: its patch embedding is a one-layer encoder already, and the step from there is to predict and dream in that space.

**Discrete frame codes (vm-00135, 2026-11-29; the owner's word; a look on one seed an arm).** vm-00134's code with every number rounded to one of 8 or 2 levels, the predictor giving the chances of the levels as the token model's bins do, the dream taking the most probable level.

- **Where little of the code moves, a discrete code is a clear gain.** In the court the ball is held in most dreams for 18 and 22 ticks (8 and 2 levels) against 12 with the code not rounded and 9 on patches; the frames are valid more often than the token model's (.820 and .918 at tick 8 against .723); next-frame skill and the pace are kept.
- **Its long dream serves without dice:** 12 balls in 32 dreams (the world 12) with 2 where none is served, and a ball in the court at tick 200 in .844 of the dreams (the unrounded code .406, patches .469). The serve comes late and mostly at one place: my reading, the window of 32 frames shows that a serve is overdue, and the sharp code makes it one ball.
- **Where much of it moves, it dreams as well as vm-00134's code and more cleanly, and pays at the next frame.** In the disc world the food is held as often and the poison a little less often, neither more often, next-frame skill on new discs falls (.446 and .400 against .529) and the pace falls back toward the token model's; the dreamed discs fade less, and the long dream stays a clean world that loses things where the unrounded code's falls apart.
- **Why (my reading):** the court's code is nearly still (.078 of its numbers change their level at a frame) and the eye sets it nearly as bits; the disc world's is busy (.487 change), and which number crosses a level next depends on where it sits between two levels, which the rounding takes out of the predictor's input.
- **The control** (the unrounded code without the painted frame in the predictor's loss): in the court as vm-00134's code for the ball and the next frame (the ball 14 ticks; fewer valid frames late in the dream), in the disc world a far worse dream (the food held at tick 8 in .186 of the dreams against .271, the dreamed discs down to 405 bright pixels at tick 32). The court's gain is the rounding's; in the disc world the rounded code holds the discs as well as vm-00134's code did with the painted frame's help, and the two together were not tried.
- **What it says for the plan:** exactness and pace are not one trade: in a world of small things on a still ground a discrete state gives both. What stands in the way in the disc world is a code that changes everywhere at every tick; Dreamer's eye is taught by its predictor to change only where the world does, and ours is not.

**The picture error for a rounded code (vm-00136, 2026-11-29; the owner's word; one seed, four disc lives run twice).** The cell vm-00135 left empty: a rounded code whose predictor also learns from the picture the hand paints of its next code.

- **Two runs of one life differ by more than the differences the experiment set out to read:** by up to .080 of the food held at tick 8. By that yardstick the rounding alone, the picture error alone and the two together hold the food alike, and nothing like the sum of the two gains is there.
- **What holds in both runs, on the exam's new discs:** the picture error seems to help the poison in a rounded code as in the unrounded one (the nearest two runs are closer than two runs of one life differ by); with the picture error of the expected code a rounded code's dream fades less (with the expected code 692 and 741 bright pixels at dreamed tick 32 against 634 and 671 with the rounding alone and 575 and 594 unrounded (the world 695); with the picked code 657 and 709, not decided); the rounding costs at the next frame, and painting the picked code brings back a part of that and of the pace. On the lives' own discs what is held and the pace cannot be told apart. With bits the picture error harms (one run).
- **Neither thing lifts the food's reach on new discs above what patches have; both set it from below.** Patches, the unrounded code with the picture error and the 8-level codes with it or without all hold the food in most dreams for 5 or 6 ticks; the poison is held a tick longer with the picture error than on patches. vm-00122 found one thing that lengthens it for the token model's own discs, a longer life, and nothing yet for new discs.
- **A rounded code's dream in a busy world is one of many** (found by an independent review of the code): the same weights dream a stretch differently in another batch, on another card or on the CPU: with 8 levels in most stretches by the eighth tick. My reading: many picks of the most probable level are near ties, and the last bits of the arithmetic decide them. The exam's shares held are steady to about .03 with the card and its valid frames to about .05; a single dream, a strip or a video is a sample.
- **What it says for the plan:** this model's numbers need a yardstick of their own before a small difference is read: two runs of one life, and the same card. The sharpness that a discrete state buys in the court does not carry over to a world where the code changes everywhere at every tick; there, as I read it, the pick itself is close to a throw of dice. A code that moves only where the world does (Dreamer's eye is taught to give one) remains the open step, and a longer life or a watched world with variety the open question for the reach.

**Where a dreamed disc goes wrong (vm-00137, 2026-11-29; the owner's word; existing weights, seed 1, no new life: a look).** Asked where the effort should go first, I named one thing, the precision of motion in the dream, and the owner took it. Steps 1 and 2: a yardstick in pixels (a finer reader of a disc's place; the part `drift` of `wm_measures.py`: how far behind and to the side a dreamed disc is, its steady error in px a tick along and across its course) and a probe of where the error enters, on fifteen checkpoints of vm-00120 to vm-00136.

- **A dreamed disc is not lost, it is misplaced.** At dreamed tick 8 a food disc that flies straight is in the dream in .935 to 1.000 of the cases and within 2 px in .224 to .565; a ruler through the last two frames holds .986. Every model, on patches or on codes, rounded or not, is off its heading by .30 to .39 px a tick (the ruler: .08) and goes .78 to .94 of the true way.
- **The state is not where the place is lost.** A disc painted back from the code of a real frame is a median .025 to .029 px from its true place, and a ruler through two repainted frames is off by .04 to .06 px a tick, where the same models' dreams are off by .34 to .37. The patch tokens are the frame itself.
- **The error enters twice:** at the first dreamed tick, from a wholly real history (the food .24 to .49 px to the side), and in the dream, where every tick adds more than the one before (the eighth .55 to .80 px).
- **A longer history is not used for the course.** Shown 2 real frames the dreams are off by .31 to .45 px a tick, shown 8 or 32 by .28 to .39; a ruler through the same frames goes from .076 to .017. This bears on "the window, then memory" below: as things stand a longer window or a memory would not be read for where a thing is heading.
- **New discs cost pace; the heading is the dream's own, and a long life learns it for its own discs only** (at home .36 to .22 and .35 to .20 px a tick from 60k to 200k ticks; on the exam .37 to .38 and .33 to .33).
- **The yardstick:** two runs of one life differ by up to .058 of the heading's error and .119 of the share held on its course; the pixel numbers say where the error is and are not quieter than the share held. Two runs an arm.
- **What it says for the plan:** one-step training does not ask for the precision a dream of 8 ticks needs, and the one thing that moved the exam's course here is training on dreamed steps (vm-00121's, on seed 1: .30 and .33 px a tick against .39 and .37). Next, with the owner's word: the loss on dreamed ticks 2 to 8 in the code model, the gradient passed back through the dream (vm-00138, below: on two seeds it gained, at home and on the exam alike).

**A loss on dreamed ticks (vm-00138, 2026-11-29; step 3 of the owner's word; the code model, seed 1 in two runs an arm and seed 2 in one: a look).** vm-00134's transformer on frame codes whose predictor also learns from dreamed ticks 2 to 8 of every window (`latent_wm.py --ahead 8`: the dreamed code against the eye's code of the real frame, and the frame painted from it against the real one), with the gradient passed back through the dream, and a control of mine that feeds the dreamed codes in without their gradient. The second seed is mine, added after a review of the report: in vm-00121 seed 1 was the only one of six seeds where dreamed steps gained on the exam.

- **With the gradient it is the largest gain so far in how long a dreamed food disc is held, on both seeds and on new discs.** On the exam the food is held in most dreams for 9 ticks in all three lives against 5, 5 and 6 without the loss (the ruler through the last two frames 10), the poison for 9, 9 and 10 against 6, 6 and 7 (the ruler 13). A food disc on its course is off its heading by .182 and .207 px a tick against .354 and .321 on seed 1 and by .223 against .357 on seed 2 (the ruler .078). Up to dreamed tick 4 the dream holds more discs than the ruler, which knows no bounce (seed 2: the food in .830 of the dreams against .807); from tick 8 on the ruler is ahead.
- **Next-frame skill on the exam did not pay** (.582 and .583 against .529 and .541; seed 2 .531 against .506).
- **How much of the gain needs the gradient through the dream is not settled.** The control takes the food's heading to .245 and .217 px a tick on seed 1 (three quarters of the gain by the means of two runs, .55 to .93 by which runs are paired) and to .307 on seed 2's one run (.38 of the gain; the arm leads it by .083, where two runs of one life have differed by up to .058, but one more run of the control could close most of that). It holds the food for 8, 8 and 7 ticks, and the poison as long as the arm does (9 and 9 ticks, and 10). This bears on the universal model: its dream passes through a decoding of pixels and carries no gradient, and it already has training on its own dreamed steps (self-forcing); what such training can give there is a part of the gain, of a size not yet known.
- **In a long dream the lives with the gradient keep their food discs.** At tick 200 of a dream a frame has 1.81, 2.00 and 1.94 patches like a food disc (the world 1.97); the poison discs are partly lost in two of the three. Without the gradient the food is gone by tick 100 on seed 1 and a third of it by tick 200 on seed 2 (a scratch count). The universal model's long dream of the disc world already keeps its discs (vm-00122), so this is the code model's matter.
- **The gain does not stay with a life's own discs** (the food's heading on seed 1 .189 and .188 px a tick at home, .182 and .207 on the exam; seed 2's exam gains too, .223 against .357), so it is not what variety in the watched world would add.
- **Open, because seed 2 has one run:** the control's share; whether the dream stops fading (on seed 1 both runs with the gradient have 720 and 779 bright pixels at dreamed tick 32 against 575 and 594, the world 695; seed 2's run 600 against 568; the control's two runs on seed 1 are 177 apart); for the poison the lives with the loss use real frames beyond the eighth on seed 1, and on seed 2 the life without the loss gains as much from them, so nothing is read from it for "the window, then memory" below.
- **What is left and what is not known:** the ruler is still 2.3 to 2.8 times finer in the food's heading; a life takes two to four and a half times the time a tick, and no life without the loss was given that much; with the gradient the food's first dreamed tick falls further behind; no code model dreams the dots for long; the court, a K other than 8, a rounded code and seeds 3 to 6 were not run.
- **What it says for the plan:** vm-00137's reading held in its outcome, not in its mechanism: the first dreamed tick got hardly finer; the dream's error grows more slowly. What differs from vm-00121's self-forcing in the universal model, which gained nothing on the exam over six seeds: every window has dreamed ticks (there 2 of 7), 7 of them (there up to 3), 24 real frames stand before them (there the window is 8 frames), the dreamed ticks are learned beside the real ones and not in their place, and codes are fed back as they are where pixels are decoded. Which of these matters is not known. Bringing it home needs real frames enough before the dreamed ones: a longer window, or fewer tokens a frame.

**The same loss in the universal model (vm-00139, 2026-11-30; task 00152; the owner's word; seeds 1 and 2, one run a life: a look).** The universal model's dream passes through a decoding of pixels and carries no gradient, so it can have vm-00138's loss only in the form of that experiment's control. Its self-forcing was made like the code model's loss in the three ways the two differed: every replayed window gets dreamed steps, as a copy added to the update so that they are learned beside the real ones (`online.sf_beside`), and 8 real ticks stand before 8 dreamed ones in a window of 16 (`online.sf_fixed`): U8, beside the window of 16 alone (P16, its baseline) and the cheap form in the window of 8 (U3: 1 to 3 dreamed steps), vm-00120's OD and vm-00121's SD3.

- **The transfer did not come.** On the exam U8's food is off its heading by .328 px a tick against its baseline's .295 on seed 1 and by .454 against .423 on seed 2 (a gain, by the line set beforehand, was lower by more than .058 on both seeds), and held in most dreams for 7 ticks against 7 and for 4 against 5 (the ruler 10). Next-frame skill pays (.353 against .466; on seed 2 .161 against .192, where it had been .023 above at 50,000 ticks).
- **At 60,000 ticks the poison is ahead on both seeds** (held for 10 ticks against 8 and for 8 against 7; the ruler 13); on seed 1 that lead is the last 10,000 ticks'. On the lives' own worlds U8 is ahead of its baseline (the food held for 8 ticks against 6 and 7) and the next frame pays nothing.
- **A lead, not settled: where U8's food loses on the exam.** After a turn or a push inside the last 8 real ticks the food's first dreamed tick is further to the side than the baseline's on both seeds at every checkpoint (at 60,000 ticks .504 and .785 px against .319 and .533); on seed 2 the food after a turn is behind in every number, and on a straight flight (late in the life) only in its pace, on seed 1 the first dreamed tick is worse on a straight flight too. Shown only the 8 real ticks its training dream begins from, U8 is ahead of its baseline on both seeds (the heading .224 and .280 against .279 and .432). The later dreamed ticks pay too. Why is not known, and neither is whether the cost comes from the dreamed steps or from the copies' weight in an update (a step of the second half of a window with real inputs is 64 of U8's 240 step-losses against 64 of P16's 128; a life with the copies and no dreamed step was not run).
- **The two cheap arms gained what was gained, and neither is explained.** The longer window alone: on seed 1 the food's heading .295 against OD's .391, held for 7 ticks against 5, next-frame skill .466 against .355; on both seeds the poison (held for 8 ticks against 5, and for 7 against 5); not a longer history at the exam. The cheap form: seed 1 as the old self-forcing (.282 against .391, 7 ticks against 5); seed 2 short of the line by .003 (.404 against .459, 5 ticks against 4) with next-frame skill .304 against .199, where SD3 has .508 and 4 ticks. Both give an update more to learn from memory, which was not separated.
- **The crude dream of training does not show as the reason at the end of the lives** (the exam dreamed with the training's 2 decoding passes is nearly the settled dream); earlier in a life it was not tested.
- **What it says for the plan:** dreamed steps without a gradient have now been tried in the universal model in three forms (2 windows in place, a copy of every window with 1 to 3 steps, 8 steps after 8 real ticks), and none holds the exam's food longer than the longer window alone (7 and 5 ticks; the plain model 5 and 4; the code model with the gradient 9). What is left of the differences to the code model's loss: the state fed back as it is (codes there, decoded pixels here), and the gradient through the dream. The universal model's input already reads a value as its two bins (`model.in_bins`), so a dreamed frame can be given as the predicted chances of its values, and a loss on a dreamed tick can then pass back through the dream.
- **The yardstick of this model:** its own two runs of seed 1 differ on the exam by .021 and .033 of the food's heading (vm-00137's .058 was the largest over six lives, four of them the code model's), up to .064 of the food held at tick 8, .024 of next-frame skill and a tick of either reach.

**A CNN that only dreams, and the same CNN seeing (vm-00140, 2026-11-30; task 00153; the owner's idea; seed 1 with two runs of the main lives, seed 2 once: a look).** vm-00131 and vm-00132 with a CNN in place of the transformer (`dev/dream_cnn.py`, beside the universal model): the net is given the last 8 frames of its own dream, each with an offset that takes a gradient step at every tick, and gives the next frame; the real frame is only the target. Beside it the same net shown real frames (mine).

- **The idea works while the model lives, on both seeds:** a food disc within 2 px in .995, .994 and .998 of the last third's pictures, under copy by tick 5,000; its true dream holds a food disc at dreamed tick 4 in .875, .875 and .943 of the dreams; a dream of 200 ticks stays a disc world. With no correction: the scenery.
- **Frozen:** with the weights frozen the corrected state still follows the world on both seeds if the correction's step is held at the size the life left it (a replay of the 2,200 frozen ticks: the food within 2 px in .996, .996 and .989 of the pictures); as the lives themselves ran on, with that size still adapting, seed 2 drifted out of step (.294), a flaw of the step rule that an independent reader found.
- **The dream:** what frozen weights cost on seed 2 is the dream: in step, its true dream holds the food at dreamed tick 4 in .226 of the dreams where the learning life has .943, and on the exam, which is sat with the weights frozen, it holds the food for 2 ticks; on seed 1 frozen and learning dream alike, and the exam's food is held for 8 and 9 ticks (its heading off by .252 and .248 px a tick).
- **The control:** the same CNN shown real frames keeps the exam's discs in place as long as the best model so far: the food held for 9, 10 and 9 ticks and the poison for 11, 10 and 11 (a ruler 10 and 13; the transformer on patches 5 and 4, and 5 and 5), a food disc off its heading by .217, .185 and .156 px a tick (the transformer .391 and .459; the code model with the gradient through its dream, vm-00138: 9 ticks, 9 to 10, .182 to .223), with no loss on dreamed ticks, no memory in its update and 964,896 parameters; its frames are worse than that model's (next-frame skill on the exam .257, .262 and .340 against .582, .583 and .531: it repaints a new disc toward the size of its own); not an equal budget, and which part of the net does it is not shown.
- **What it says for the plan:** another form of predictor keeps a dreamed disc in its place, with no loss on dreamed ticks, as long as the code model that needed such a loss and its gradient, and longer than any form of dreamed steps did in the universal model (vm-00139). Every model before was a transformer over patches or frame codes; this net keeps the frame's grid from its input to its output. It is place, not picture (its frames on new discs are worse than the code model's), not an equal budget, and which part of the net does it is not shown. It predicts pictures only: what the universal model takes from it is the owner's decision.

**The owner's time model, and a slower world (vm-00141, 2026-11-30; task 00154; seed 1, one run a life: a look).** The owner: one tick is about 1 ms of virtual time, the model should predict about 100 ticks ahead, so the worlds should move far slower per tick (a thing a person can follow: about .06 px a tick, where the food disc moves 1.5); "maybe slowing down a bit will allow us to estimate how model will adjust". The disc world slowed 4 and 16 times (`env.slow`), the transformer on patches and the CNN that sees, 60k ticks, the dream judged at equal distance: the model is shown and dreams every world tick and the measures read every 4th or 16th dreamed frame (`Exam(fine=)`, `Fine`).

- **Slowing breaks the dream in both models:** the CNN holds the exam's food for 9, 4 and 1 ticks and the poison for 11, 4 and 2 (a ruler 10, and 13, 12 and 12); the transformer the food for 5, 2 and 1 and the poison for 5, 3 and 2. Slowed 16 times that is the floor of the last frame held still.
- **A rolled tick loses as much as before:** the CNN's dreamed food falls behind by .091, .084 and .062 px a rolled tick where the disc moves 1.5, .375 and .094 px, the transformer's by .192, .195 and .088. A disc stands in the dream once it moves less in a tick than the dream loses in one.
- **A window over the same world time** (the owner's word: 32 ticks slowed 4 times): nothing for the CNN's food, 6 ticks against 4 for its poison; the transformer's food 4 ticks against 2 (not slowed 5), a third of the way back at tick 8, with four times the learning an update.
- **What limits the dream differs with the speed** (two counts without a model, on straight flights). A straight line through the first and the last of 8 consecutive ticks, rolled a tick at a time on its own sharp frames, holds the food at tick 8 in .652 to 1.000 of the cases slowed 4 times (the CNN's dream .205) and in .008 to .211 slowed 16 times (the dream .031). Slowed 4 times it is the model; slowed 16 times with 8 consecutive ticks it is the rolling of a sharp frame itself.
- **The slowed lives were still changing at their end** (the pace rising, the heading not); at as much world time the CNN slowed 4 times is behind the CNN not slowed. Where a slowed life levels off is not known.
- **What it says for the plan:** at 1 ms a tick a food disc would move about .06 px a tick, as little as the CNN's dream now loses in a rolled tick. A dream of so slow a thing needs somewhere to keep a part of a pixel from tick to tick (a state that is not a sharp frame; the owner's movement vectors would be one), or a window spread over more world time that the model learns to use whole (rolled on 8 frames 16 ticks apart the ruler holds the disc when it draws its line through all of them), or must not be rolled a tick at a time. A longer window alone did not do it for the CNN, and a transformer's long window is paid in tokens (a window of 32 ticks runs 9.4 times slower than one of 8; half the layers gives back 1.9 times, patches of 16 px 6.2 times).

**A slowed life run for as much world time (vm-00142, 2026-12-01; task 00155; the owner: "yes lets do #1 and #2"; seed 1; three runs of each life to 60k ticks, one to 240k: a look).** vm-00141's slowed lives were young (a quarter of the world time of the lives not slowed) and each was run once. The CNN that sees in the disc world slowed 4 times, with a window of 8 ticks and with the owner's window of 32, run a second time to 60k ticks and once for 240k ticks, every checkpoint scored (10k ticks apart) beside the life not slowed at its six checkpoints. No new code.

- **With the window of 32 ticks the food is dreamed as in the world not slowed from about 130k ticks on:** held for 8.2 dreamed ticks (7 to 10) over the last quarter of the life, its heading off by .220 px a tick, .954 of the true way gone, against 7.8 ticks (6 to 10), .250 and .917 (a difference of 0.4 ± 0.9 ticks: none seen, to about a tick). The poison is level at 130k to 180k ticks (8.2 ticks) and about 2 ticks behind after (6.5 against 8.5).
- **With the window of 8 ticks the dream levels off below:** the food held for 5.5, 5.5 and 5.0 ticks by quarters from 70k ticks on, the poison for 3.3 to 3.8 ticks.
- **What that shows and what it does not:** slowed 4 times, a window of 8 ticks is not enough at any length tried, a window of 32 is, and 60k ticks are too few. A window between, the spread window (8 frames 4 ticks apart) run long, and any other slowing were not tried, so how the need grows with the slowing is not known. vm-00141's "a rolled tick loses as much as before" and "a longer window does nothing for the CNN's food" were young lives' and one run's; its finding for the world slowed 16 times is not touched.
- **A checkpoint is a sample of a life.** The life not slowed holds the exam's food for 6, 8, 10, 6, 8 and 9 ticks at its six checkpoints, and its second run swings the same way. Two runs at one tick do not give a checkpoint's uncertainty; a reading is a mean over checkpoints. vm-00140's "9 to 10 ticks" for this CNN is 7.8 over six moments.
- **A part of the heading's error is a drift that all dreamed discs of a kind share** (counted on the scored files): a third of the CNN's squared heading error in the world not slowed, about two thirds in a slowed life's first 60k ticks and .39 after; the same vector in two runs and in two nets at one tick; the swing of a checkpoint goes with its size. In the slowed world about a third of it goes with the way the life's own discs of that kind are moving at that tick. The reading that a learner taught by the newest tick alone holds some of the present in its weights is not tested; the transformer, whose update has memory in it, has a small drift slowed 4 times and one as large as the CNN's in the world not slowed.

**Which window a slowed world needs (vm-00143, 2026-12-01; task 00156; the owner: "do #1 and lest do #2"; seed 1, one run a life: a look).** The same CNN slowed 4 times for 240k ticks with four more windows: 8 frames 2 and 4 ticks apart (15 and 29 ticks), 16 frames every tick and 2 ticks apart (16 and 31 ticks), beside vm-00142's 8 and 32 frames every tick. No new code. Read over the 12 checkpoints of the second half of the life.

- **A window of 16 consecutive ticks does as well as 32 for the food:** held for 8.25 dreamed ticks against 8.33 (0.08 ± 0.26 by the checkpoints, ± 0.45 taking the lives as independent), the heading .204 px a tick against .212; the pace, the next frame and the first dreamed tick lean a little to 32, and the poison is about a tick behind. That is twice the window of the world not slowed, not 4 times.
- **Frames spread over as many ticks do not do it on the exam:** 8 frames hold the food for 5.2 to 5.5 ticks whether they span 8, 15 or 29 ticks, and 16 frames 2 ticks apart for 6.6.
- **The loss is on food discs smaller than the life's own two** (found by the independent reader; counted again, and tested on two exams of chosen sizes on a spare seed). On the exam's food discs under 9 px only the lives with 16 or more consecutive frames hold the food (8.3 and 8.6 ticks against 3.7 to 5.6); on discs of about the life's own sizes a longer span does help 8 frames (7.2 ticks against 5.5) without reaching 16 frames, and 16 frames 2 ticks apart are within about a tick of 16 every tick. The life not slowed has no such split. Whether small discs or sizes the life has not seen are the matter is not told apart, and why consecutive frames matter for it is not known.
- **For the poison a longer window helps however it is made** (3.67 ticks with 8 ticks, 5.50 to 7.33 with the longer ones).
- **What it means for the order of work:** the window to try in the universal model slowed 4 times is 16 consecutive ticks; and the exam's verdict on a cheaper window may be a verdict on a life that knows two disc sizes, which is the old case for variety in the watched world.

**Does the transformer keep learning in a slowed world (vm-00144, 2026-12-01; task 00157; the owner: "yes to both and we need to understand if transformer keep learning or there is a plateu happening"; seed 1, one run a life: a look).** The one watching transformer slowed 4 times for 240k ticks with a window of 16 ticks and, mine, with its window of 8; every checkpoint scored; no new code.

- **No plateau was reached:** by the reading set beforehand the life with the window of 16 ticks is still learning at its end (the exam's food held at dreamed tick 8 in .347 of the cases in its last quarter against .289 in the third: .057 ± .023; on two exams of other discs .085 ± .013 and .067 ± .023). Whether the food still rose inside the last quarter cannot be read; the poison did. The gains have shrunk since the first quarter, and where the life levels off is not seen.
- **It is well behind the CNN in the same world:** 5.83 ticks of the food over its last quarter, where the CNN with 16 frames is level at 8.0 to 8.5 from 130k ticks on. Beside the transformer not slowed (another exam) it is in between the two windows (6.33 ticks with 16, 4.67 with 8).
- **The next frame of new discs levels off** (from 130k ticks on) **while their dream was still improving,** and while the life's own next tick goes on improving.
- **The window of 16 ticks does far more than the window of 8** (5.50 ticks against 2.67 over the second half; an update also learns from twice the ticks of memory, not separated). With 8 ticks the life is still learning its food too, slowly.
- **In its last quarter the life with 16 ticks holds food discs smaller than its own for about a tick fewer than the larger** (5.00 against 6.17), where the CNN with 16 frames holds both alike (found by the independent reader).
- **The checkpoints of lives that share a seed swing together** (the CNN's with the transformers'), so a second run of a seed is not an independent look at such a verdict; another seed is.
- **What it means for the order of work:** in a slow world the universal model learns its dream far more slowly per tick than the small CNN does, and a life of 240k ticks does not show its level. Before anything is built on a slowed transformer life: another seed and a longer life, or a faster model; and what the CNN has that the transformer lacks is a question of its own.

**The transformer in a slowed world, another seed and twice as long (vm-00145, 2026-12-03; task 00158; the owner: "#2 lets do that as well (480k ticks)"; seeds 2 and 1, one run a life: a look).** The same life for 480k ticks on seed 2 (the owner's word) and on seed 1 (mine); every checkpoint scored; no new code.

- **The owner's question:** on neither seed did the last 120k ticks add more than a few hundredths to the share of the exam's new food discs held at dreamed tick 8: seed 1 .401, then .393 by the quarters of its second half (−.008 ± .015; .010 ± .017 and −.009 ± .014 on two exams of other discs), "a plateau" by the plan's words, at 7.0 ticks; seed 2 .203, then .223 (.019 ± .010), "not settled" by the plan's rule, 4.7 ticks at its end, its finer count (0.25 ± 0.10 ticks a quarter) and its poison still rising; the two steps cannot be told apart (.028 ± .018), and both lives are far under vm-00143's CNN with 16 frames (.545, 8.3 ticks; a ruler .590); vm-00144's "still learning at 240k ticks" repeats in a second run of seed 1 (.076 ± .017), where the second 240k ticks then add about .03 to .04 (.039 ± .018; .027 ± .014 without one low checkpoint), and does not repeat on seed 2 by its own number (.008 ± .011; its second 240k ticks added .049 ± .009).
- **A life's level on this exam is a mean over disc sizes:** seed 2 (own food discs 8.8 and 8.9 px) holds the exam's 14 food discs under 9 px for 6.3 ticks over its last quarter and was still learning them (1.17 ± 0.17 ticks more in its second 240k ticks), its 8 discs up to .6 px larger more slowly (0.42 ± 0.14), and its 10 discs a pixel and more larger for about 2 ticks, getting worse on the working exam; seed 1 (own 9.5 and 10.9 px) gained 0.87 ± 0.18 ticks after 240k ticks on the exam's 18 discs of 9 px or more and nothing on the 14 smaller (−0.23 ± 0.29; 7.7 against 6.0 ticks over its last quarter, and the same lead on two exams of other discs); on two exams of chosen sizes (the earlier checkpoints predicted beforehand) seed 1's second 240k ticks added 0.97 ± 0.12 ticks on the large discs and nothing on the small (−0.29 ± 0.30), and seed 2 holds the small discs at dreamed tick 8 in .352 of the cases and the large in .116.
- **Small discs or sizes the life has not seen: by every count here, the sizes.** On exams of one food size each (the first independent reader's ladder; one checkpoint a life) the loss is on both sides of a life's own sizes: seed 2 at 480k ticks holds a new disc of 8.8 px for 5.56 of the first 8 dreamed ticks, one of 7.8 px for 4.89, one of 6.8 px for 2.59, one of 9.8 px for 2.68 and one of 10.8 px for 1.40 (a ruler 5.6 to 6.6); so by these counts vm-00143's question, small discs or sizes the life has not seen, goes to the sizes (no life was run with its own sizes set by hand, which would be the test); a life paints a new food disc toward the size of its own (seed 2 every food disc at 8.8 to 8.9 px by dreamed tick 8), and a disc that is being repainted lags on its course; in the world not slowed every model that lived on seed 2 loses the same ten of the exam's discs and none does on seed 1, and over vm-00120's twelve seeds a life's food on the exam goes with the gap between its own two food sizes (rank correlation .91).
- **Beside the CNN:** by the project's reader vm-00143's CNN with 16 frames holds the sizes nearly alike (8.1 and 8.6 ticks) and seed 1's transformer over its last quarter is 2.07 ± 0.34 ticks behind it on the exam's 14 discs under 9 px and 0.84 ± 0.34 on the 18 larger; but the CNN holds a small new disc by repainting it to about its own size (1.55 px larger by dreamed tick 8, the transformer 1.09), which that reader forgives (found by the second reader): by the centre of what is painted the CNN holds the smaller discs for about a tick fewer than the larger (6.94 ticks against 8.21) and its lead is 1.07 ± 0.33 ticks against 1.39 and .101 ± .036 at dreamed tick 8 against .162, about half on an exam of small discs; about two thirds of the distance still lies on the smaller discs, two fifths of it would go if they were held as the larger are, and at equal ticks the CNN was two ticks ahead on every size; no CNN was run for 480k ticks or on seed 2 in the slowed world.
- **Still learned, and getting worse:** the poison is far from a ruler's level on both seeds (held at dreamed tick 8 in .349 and .182 of the cases at the end; a ruler .705), still rising on seed 2 and with no rise read at its end on seed 1; each life's own next tick improves to the end; on seed 1 the next frame of the exam's new discs gets worse through the second half (skill .444, then .412; on both spare exams too), about half of the added error lying at the edge of the food discs smaller than the life's own, which it repaints toward its own size sooner than before (the other run of this seed stood at 240k ticks about where this one ends); each life's dream of its own two food discs gained up to 360k ticks, and of the last 120k nothing can be read (at 480k ticks seed 1 is level with a ruler at dreamed tick 8 at home and behind it from dreamed tick 10 on).
- **What it means for the order of work:** on seed 1 the transformer's level on new food discs did not move in the second half of a life of 480k ticks, and on seed 2 it still rises slowly, on the sizes near the life's own; both are far under the CNN, which learns the same discs in fewer ticks. Two things have to be settled before anything is built on the comparison by size: how much of "the CNN holds what the transformer loses" is the reader's leniency to a repainted disc (counted on weights at hand, with the centre rule beside the project's reader), and whether a life's level on this exam goes with the sizes it lives with (a seed whose two sizes are far apart, seed 9, with a prediction first). After them the old case for variety in the watched world (new discs of other sizes now and then). The levels of two lives on the disc world's exam are not to be compared without the lives' own disc sizes, and a reading between two ages needs more than one checkpoint an age.

**Masked attention, a tube through the past (vm-00146, 2026-12-08; task 00159; the owner: "lets do masking"; seed 1, one run a life: a look).** `model.attn_tube = W`: a token reads its own tick as before and, of earlier ticks, only the body, the move and what lies within (W − 1) / 2 patches of the place it is about to predict. vm-00144's life with W = 3 and W = 1 beside the two runs without a mask; then the masked pairs not computed, timed.

- **The dream:** by the rule set beforehand both masked lives are "the tube costs": the exam's new food discs are held at dreamed tick 8 in .239 and .304 of the cases by the two stretches of the second half with W = 3 and in .220 and .263 with W = 1, against .289 and .347, and .296 and .373, in the two runs without a mask (the yardstick .032); with one patch the cost is over the yardstick in every window of six checkpoints of the second half, with 3 x 3 in four of seven (about .05 in this run, with an uncertainty of the yardstick's order); the life with W = 3 is 30k to 50k ticks behind.
- **One patch against 3 x 3:** for the food the plan's rule reads no difference between the two tubes (.019 and .041 by the two stretches); the poison is held at dreamed tick 8 in .094 of the cases with one patch against .159 with 3 x 3 and .181 and .179 without a mask.
- **Not the next frame, and early ahead:** next-frame skill on new discs is level over the whole frame (.420 and .447 over the second half against .420 and .443) and a little lower inside the food discs' pixels (.801 and .807 against .820 and .836); in the first 60k ticks both masked lives are ahead of both runs without a mask (the food at dreamed tick 8 .095 and .071 against .049 and .046, T3 by more than the yardstick; the life's own picture under copy from tick 10,000 and 8,000 against 14,000).
- **What is lost:** the pace of a dreamed disc (a food disc on its course is .45 px with W = 3 and .96 px with W = 1 further behind by dreamed tick 8, its heading in px a tick no worse) and, for the food, whole discs (not found at all in .030 and .047 of the cases at dreamed tick 8 against .003 and .001: the independent reader's find); why is not known (the same deficit in the pace is what a life without a mask shows 60k ticks earlier); with W = 3 the poison's loss lies at the frame's edge (a split of −0.60 ± 0.09 dreamed ticks where the two runs without a mask differ by +0.21 ± 0.09; the world is a torus and the tube does not wrap; one run), and for the food no edge effect is read; with W = 1 the food's loss is on the larger discs (1.27 ± 0.12 fewer dreamed ticks for a radius of 9 px or more, 0.23 ± 0.14 under 9 px).
- **The mask belongs to the weights that lived with it:** existing checkpoints scored with the mask switched at the exam only (no new life; one mask, six checkpoints): the run without a mask dreamed through the tube of 3 x 3 holds the food at dreamed tick 8 in .119 ± .007 of the cases (.347 as it lived), and the life that lived with the tube, dreamed without it, in .036 ± .005 (.304) with a next frame far worse than copying the last.
- **The saving:** computing only the allowed pairs gives the same model (tests; the T3 life's last checkpoint scored with it gives the same exam) and saves little: alone on the RTX 4090 an update of 8 windows takes 38.4 ms (W = 3) and 30.2 (W = 1) against 39.1 with full attention at a window of 16 ticks, and 114.8 and 80.3 against 153.3 at 32; the card's memory about halves (1.78 and 1.50 GB against 3.15; 4.81 and 3.63 against 10.45), and a window of 64 ticks fits with W = 1 only; W = 5 is slower than full attention at 16 ticks (47.3 ms); the tube still reads every earlier tick (2.9 to 3.2 times fewer pairs with W = 3, 4.8 to 6.0 with W = 1), a pair fetched by its slot costs 2 to 3.3 pairs of a matrix product, and 10 ms of an update at 16 ticks (18 at 32) is not attention. `model.attn_ages` (mine): only the ticks 1, 2, 4, 8, ... back, or the last N: with the tube of 3 x 3 an update takes 22.9, 47.6 and 102.8 ms at 16, 32 and 64 ticks (19.5, 38.4 and 79.3 with W = 1), so it grows with the window and not its square; with every token of those ticks (a tube as wide as the frame) 42.5, 99.0 and 230.4 by the same kernels; a window of 32 ticks with W = 3 and thinned ticks costs a fifth more than the window of 16 does today; tested and timed, no life has run with it.
- **What it means for the order of work:** a mask inside the frame is not a free way to a faster model: it costs the dream's pace, and as built it saves little at the window of 16 ticks. What breaks the square is reading fewer earlier ticks, which is built and not yet lived. For the owner's word: thinned ticks alone as a mask (a tube as wide as the frame with the ticks 1, 2, 4, 8 back: one life, no new code, about 3.5 hours; my recommendation; built as matrix products over whole ticks it would read 2.2 to 5.8 times fewer pairs at a dense pair's price); the tube with thinned ticks at a window of 32 ticks (4.1 hours) and its control at 16; W = 5 as a mask (the arm the plan named; it cannot save time at this window); scores that would firm up the report (a spare exam, the lives' own world).

**Movement tokens, a second bottleneck beside the frame code (vm-00147, 2026-12-09; task 00160; the owner: "there can be multiple bottlenecks ... another set is movement"; seed 1 in two runs an arm and seed 2 in one: a look).** `latent_wm.py --move 8 --move_gap 4`: a second eye is given the frame 4 ticks before and the frame itself and gives 8 more numbers a cell, rounded to the code's levels; a token holds both kinds (72 numbers), the transformer predicts both and the dream feeds both back; a dreamed frame is painted from the appearance numbers alone; a second hand, which paints the present frame from the earlier frame's code and the movement numbers, teaches the movement eye alone, and a penalty holds each movement number at a mean of 0 and a spread of 1 over a batch. vm-00135's rounded frame code in the disc world slowed 4 times, with and without it.

- **The rule:** by the rule set before any life "no difference read": the exam's new food discs are held at dreamed tick 8 in .031, .049 and .062 of the cases with the movement code against .023, .027 and .017 without (seed 1 twice, seed 2; over the second half; the yardstick .03: seed 1 +.015, inside it; seed 2 +.045, above it); the number sits at the floor for this model in the slowed world (a frame held still .008, a ruler through the last two frames .590), which I had not checked before setting the rule.
- **With the most probable level:** dreamed as the rule dreams (every number of the code at its most probable level, `mode`), the rounded code's dream without a movement code slows to a stop in the slowed world: a dreamed food disc goes 1.0 px in the first dreamed tick (the true one 1.5), .45 to .61 in the third and .19 to .41 in the fifth, has gone 5.38, 5.67 and 3.44 px in all by dreamed tick 16 (the true one 24), and is held for 2.47, 2.57 and 2.21 dreamed ticks; read beside the rule (no rule was set for these, and I had seen interim values): with that decoding a dreamed disc keeps more of its speed with the movement tokens on both seeds: by dreamed tick 4 a food disc has gone .597, .647 and .660 of its true way against .473, .486 and .398 (two runs of one arm differ by .013 and .050), in the fifth dreamed tick it still goes .76, .83 and .88 px against .37, .41 and .19, and it is held for 2.86, 3.30 and 3.40 dreamed ticks against 2.47, 2.57 and 2.21 (two runs differ by 0.11 and 0.43); with the most probable level the lead in the pace is a lead in ticks of life (the lives with the tokens are where the others end 50k to 90k ticks earlier on seed 1 and 140k to 160k on seed 2) and has been closing since the second stretch (a change of −.076 ± .007 of the way per 100k ticks on seed 1 and of −.052 ± .022 on seed 2 over the second half), while the lead in the ticks held still grows; every life was still rising at 240k ticks.
- **With dice:** the stop is the decoding's (found by the independent reader of the report, who dreamed the checkpoints with dice, `score --decode draw`; counted again with a second throw): with every number's level drawn by its predicted chances the same weights without a movement code keep the disc moving (.825, .841 and .802 of the way by dreamed tick 4; held for 4.18, 4.33 and 3.75 dreamed ticks, more than the lives with the tokens have with the most probable level), so most of the lead in the pace was what the decoding costs the lives without the tokens; with dice the tokens add +.045 and +.077 of the way (seed 1, seed 2), and the food is held for 4.72, 5.23 and 4.93 dreamed ticks against 4.18, 4.33 and 3.75 (+0.72 on seed 1, where two runs of one arm differ by 0.15 and 0.51; +1.18 on seed 2) and at dreamed tick 8 in .202, .248 and .233 of the cases against .161, .166 and .142 (+.061 and +.091; the plan's rule put to these dreams reads "help" by the letter, which is no verdict: the dice were chosen after the results were known); so with either decoding the tokens hold a food disc for about half a dreamed tick to a good tick longer.
- **The heading:** the heading is finer with the tokens once the pace is taken out (the reader's find; px a tick and degrees both go with the pace): at the checkpoints where a food disc has gone .40 to .50 of its way by dreamed tick 4 it is off its heading by .174 and .167 px a tick with the tokens against .253 and .250 without on seed 1 and by .240 against .290 on seed 2.
- **Not gained or not read:** the first dreamed tick of new discs (the exam's "next frame", which in a slowed exam is a dream of 4 ticks of the model: .356 and .401 against .356 and .372 on seed 1; .314 against .256 on seed 2), food discs lost outright (.011, .011 and .006 against .007, .018 and .005), the life's own next tick; at one tick of the model no life is far from copying the last frame (skill .097, .109 and −.156 without the tokens and .069, .108 and −.080 with them), and the gain opens as the dream is rolled on.
- **Through the tokens:** existing checkpoints examined with the movement numbers changed at the exam only (mine; added after interim numbers, the expectation written first; no new life): told by the tokens that nothing moved (every movement number at its usual level, which for most cell-numbers is the level the movement eye gives a frame paired with itself) the dream stands still (a food disc has gone .003, .039 and .046 of its way by dreamed tick 4; as scored .626, .690 and .678), with only the dreamed ones so it stands still as well (.060, .080 and .102), and with the history's replaced the disc moves again in two lives of the three, slower and off its course; this shows that the transformer takes the motion from the tokens, not what they add (such weights without their tokens do far worse than a life that never had them).
- **The code that ran:** five forms of the movement eye were looked at and two sets of movement lives were stopped on the findings of an independent reader of the code; the form that ran is alive and stable, four fifths of its variance is a pattern that stands still (.78 to .80 at the end of the lives); the form the lives first ran with (each number against its running average; stopped after 22k to 44k ticks because its numbers ran away and on seed 2 its code changed under the transformer) told far more of the moment and was far ahead on the exam while it ran (the reader's find: at 20k ticks a food disc had gone .358, .363 and .303 of its way by dreamed tick 4 against .102, .087 and .201 in the lives that ran and .019, .036 and .017 without a movement code; the lives that ran reach its last level 30,000 to 60,000 ticks later); no life tells movement from eight more numbers a cell (the control, a code 72 numbers wide or the movement eye given the frame twice, was not run).
- **What it means for the order of work:** a transformer takes motion from a second bottleneck when it has one, and holds a dreamed disc a little longer for it; how a dream is drawn from the predictions counts for more here, and may do so in the slowed lives of the universal model, whose `pair` also takes each pixel's most probable value (not looked at); neither arm has a dream that holds: with dice the food is held in most dreams for 3.62, 3.75 and 3.00 whole ticks without the tokens and 4.12, 4.62 and 4.12 with them, where the transformer on patches has 5.83 in the same world (vm-00144) and the CNN that sees 8.25 (vm-00143); the largest effect in these files is the decoding's, so this is no dream to build on yet, and it does not say what such tokens add to a model that already dreams the slowed world well. For the owner's word: dice in the slowed lives of the transformer on patches (vm-00144's and vm-00145's checkpoints dreamed with `drawp` beside `pair`: no new life, a few minutes a checkpoint; it says whether "the dream loses slow things" of vm-00141 to vm-00146 is the decoding's in part there too; my recommendation); the control this experiment lacks (`--code 72` or the movement eye given the frame twice: two to three lives); the first form of the movement eye again, held in range, read on the exam as well as on the code; the movement code in the unrounded code with vm-00138's loss on dreamed ticks; longer lives; movement in the universal model (the owner's movement vectors as an input); the masking line's next life as it stood.

**The movement code at full speed, the discs and the court (vm-00148, 2026-12-09; task 00161; the owner: "lets do #1 and I suggest for now we return back 10 60k and full speed world - lets rerun experiment on that + using breakout world as well"; seed 1 in two runs an arm and seed 2 in one: a look).** The movement code of vm-00147 in the worlds at full speed, at the scale of vm-00135: the transformer on rounded frame codes (`latent_wm.py --tokens 16 --levels 8`) without it (Q), with it (M: `--move 8 --move_gap 1`, the movement eye is given the frame one tick before and the frame itself) and, a control of mine, with a frame code as wide and no movement eye (W: `--code 72`), in the disc world and the Breakout court played by a script; 18 lives of 60k ticks, seed 1 in two runs an arm and seed 2 in one, a checkpoint every 5k ticks (`life --save_every 5000`, new on the command line), every checkpoint scored on the exam with the most probable level and the six of the second half with dice as well, all on the RTX 3090; the rule set in the plan before any life, on a number checked beforehand not to sit at a floor (the discs: the food held at dreamed tick 8; the court: the ball held at dreamed tick 16; both decodings; the yardstick what two runs of seed 1 differ by, at least .03).

- **The rule:** by the rule set before any life the disc world reads "the movement code helps", with both decodings: the exam's new food discs are held at dreamed tick 8 in .397, .354 and .343 of the cases with the movement code against .272, .276 and .294 without (seed 1 twice, seed 2; the most probable level; over the second half; the yardstick .043: seed 1 +.101, seed 2 +.049) and in .377, .335 and .322 against .248, .274 and .273 with dice (the yardstick .042: +.095 and +.049).
- **How firm:** seed 1 carries it and seed 2 is a near tie (the independent reader's find, counted again with the project's scoring: a second throw of the dice and three exams of other discs, nine readings in all): on seed 1 both movement runs are above both baseline runs at every checkpoint of the second half and the lead is over the yardstick in every reading (+.071 to +.101); seed 2's lead is above zero in every reading (+.031 to +.049; +.041 over four exams), over the yardstick in 6 of the nine, and one run against one run; with a second throw of the dice the rule reads "no difference read" (+.041 against a yardstick of .051), and the yardstick, one difference of two runs, itself moves between .030 and .065 by the exam and the throw.
- **Movement or a wider code:** the control reads "not told apart" by the rule: at dreamed tick 8 the gain is the movement eye's on seed 1 (both runs with the code 72 wide are level with the baseline, .277 and .285, and the movement lives are above them by +.094, in every reading) and on seed 2 the wider code lies between the two others (.321; over four exams M less W +.024 and W less Q +.017); at the next frame the gain is the movement eye's on both seeds (the reader's find): next-frame skill on new discs is +.032 and +.019 above the baseline's and +.032 and +.027 above the wider code's, at every checkpoint, with both decodings and over four exams, and the wider code gives none of it (−.001 and −.008); the control holds the token's width equal and nothing else (a second eye with a teacher of its own is not told from movement).
- **What the gain is:** a food disc is held for half a dreamed tick to a tick longer (+1.05 and +0.51 of the first 16 dreamed ticks) and keeps more of its pace (+.043 and +.027 of the true way by dreamed tick 8); the heading is no finer at equal pace (vm-00147's finer heading does not repeat); read by the centre rule, which does not forgive a repainted disc, the gain is the same (+.106 and +.044); the two decodings agree at full speed (the baseline's dream with the most probable level does not stall as it did in the slowed world).
- **By the size of the exam's discs:** where seed 2's gain lies (a split found afterwards by the reader, one run a life): on the exam's food discs under 10 px (+.061, where seed 1 has +.092) and not on those of 10 px and more (+.005), which no life of seed 2 holds in more than about a fifth of the cases with or without the movement code (its own food discs are 8.8 and 8.9 px, seed 1's 9.5 and 10.9).
- **Breakout:** the court reads "no difference read": the exam's balls are held at dreamed tick 16 in .543, .507 and .547 of the cases with the movement code against .507, .509 and .567 without (seed 1 +.017, seed 2 −.021, the yardstick .036; with dice +.020 and −.052); over nine readings seed 2's movement life is below its baseline by more than the yardstick in 6; no other number of the court moves on both seeds; the wider code leans above the baseline there (on both seeds in 9 of the nine readings) and the movement lives below it: a lead, not a finding.
- **The code:** the movement code is alive in both worlds (the pass mark set beforehand is met in all six movement lives) and the transformer leans on it in both: with every movement number at its usual level at the exam the disc dream slows to a quarter to a third of its pace (a food disc has gone .270, .214 and .352 of its way by dreamed tick 4; as scored .903, .901 and .937) and holds no disc at dreamed tick 8, and the court's ball is held at dreamed tick 16 in .136, .081 and .171 of the cases (as scored .543, .507 and .547), its pace kept; the next frame is read from the last real frame's movement numbers (with those alone at their usual level next-frame skill falls from .510, .497 and .401 to .311, .309 and .279); what the code tells by itself (the reader's test, made again: the second hand given another moment's earlier picture with this moment's code): in the disc world and in the court on seed 1 it says how the earlier picture changed and not where anything is (the painted paddle is where the other moment has it in .973 and .965 of the cases), and on seed 2's court it carries the paddle's place (.734) and not the ball's; my first report had read the court's code as a second code of the frame, which was wrong.
- **What it means for the order of work:** a second bottleneck that is told to carry movement gives the transformer the last step of every moving thing, and one tick ahead that is a gain a wider code does not give, on both seeds; rolled on for 8 dreamed ticks it holds a food disc a little longer on one seed for certain and on the other perhaps; with the movement code the food is held in most dreams for 6.00, 5.67 and 5.33 whole ticks against 4.67, 5.17 and 5.00, where a ruler through the last two frames as seen holds it for 10 and vm-00138's loss on dreamed ticks held it for 9, so the dream is still far from a ruler's, and the larger gains so far are the loss on dreamed ticks (vm-00138) and, in the slowed world, the decoding (vm-00147). A life's level on the disc exam goes with its own disc sizes (vm-00145, again here): a difference between seeds is read by the size of the exam's discs before anything is made of it. For the owner's word: the disc world's result made firm before building on it (seed 2 run a second time and seeds 3 and 4, the three arms, 60k ticks: nine lives, about three and a half hours, no new code; my recommendation); the control still lacking (the movement eye given the same frame twice); the movement code with vm-00138's loss on dreamed ticks; the first form of the movement eye held in range; a longer gap (`--move_gap 4`); and what is open from vm-00147 (dice on the slowed lives of the transformer on patches; movement in the universal model).

**One net both ways, a bottleneck state formed by backprop (vm-00149, 2026-12-10; task 00162; the owner's idea of 2026-12-09: "frame(t)->[encoder]->[bottleneck state] and backprop bounce back to reduce the error ... [bottleneck state]->[reversed encoder]->predicted_frame(t+1)"; of what goes into the encoder: nothing, the state is carried over and changed only by backprop; "the idea was to see if model learns to dream using real frame->[encode]->bottleneck-[reverse encode]->frame+1 with learning off"; "yes lets do this - agree with the plan - and lets use normal speed worlds"; one seed, one run a life: a look).** `dev/both_ways.py` (PyTorch, beside the universal model): one net with one set of weights, run down from pictures to a state of 768 numbers and up from the state to pictures (the same kernels and matrix, each as its exact transpose; 3,841,989 parameters); the picture side holds 5 frames, the last 4 and the one after them; N, the owner's scheme: the net is never given a frame, the state is carried from tick to tick and changed only by the gradient of its painting's error against the frames known so far (16 fast steps a tick), the weights take one slow step a tick, the down pass is never run; S, the control: the same net with the state made by the down pass from the real last 4 frames; with learning off a window becomes a state by the fast steps or by the down pass, and a dream is the up pass's next frame joining the window again and again; the court and the disc world at full speed, 60k ticks, seed 1, one run a life.

- **While it lives:** the world comes into the state by backprop alone: N's picture of each tick's frame, made before the frame is used, is in step within the first thousands of ticks in both worlds, ahead of the net that sees over the first 5k ticks (skill against the mean frame: the court +.421 against +.258, the discs +.420 against +.216) and behind it from tick 6,000 (the court) and 7,000 (the discs) on; the world is in the state, not in the weights (the independent reader's control: with a state that never moves the same life paints the scenery, +.025 and +.000); it follows and does not predict (under copying the last real frame in no stretch of either life).
- **It does not hold:** as built it does not hold: the lives first started (16 fast steps of .03, a usual gradient size for each number: the first pilot's choice, which I had read from the short lives' last ticks alone) collapsed, the disc life within 5k ticks: a dead state (found by the independent reader of the code, counted again): the state walks to where every unit of a layer of the up pass is shut (a GELU far below zero gives exactly nothing), the painting no longer depends on it, the gradient at it is exactly zero in all 768 numbers and no fast step can move it, and a state grown anew with those weights goes back to the same place (the report's reader); with the calmer setting a second pilot took (.01, one usual size) the lives of the report lose the step more slowly (the court from +.442 to −.069 against the mean frame, the discs from +.432 to +.142); by the plan's words for the last 10k ticks N ends as "the scenery" (the court) and "follows the world" (the discs).
- **Why it loses the step:** why the report's lives lose the step is not settled (the report's independent reader, counted again): their states never lost their gradient (exactly 0 in none of the 768 numbers at any checkpoint); units of the up pass do shut as they lose it (the discs' first transposed convolution 26% shut at 10k ticks and 85% at 15k), but the control, which holds, has as many (96% of a layer from 5k ticks on); with the weights frozen a GELU state in step slides in the disc world where that layer has begun to shut (its own 4 frames from 19.1 to 28.5 grey levels in 2,300 ticks, the mean frame 29.8) and holds in the court, and with units that cannot shut (`--act leaky`) it holds for 10k frozen ticks in both worlds: shut units are the likely cause, not shown for a life; in life the look with leaky units (two lives of 20k ticks, not part of the plan's readings) shows no difference from the better of two GELU runs of the same setting (the discs' own 4 frames at 18k to 20k ticks 16.0 grey levels against 16.2, where the report's GELU life has 23.5).
- **Learning off:** with learning off the scheme encodes and does not predict: where the state is sound (the short lives with leaky units) real frames keep the 768 numbers in step by the fast steps alone for 10k ticks with the weights frozen (the court's paddle within 2 px in the state's picture of its newest frame in .945 of them), but the fifth picture, trained to be the next frame, is no nearer the next frame than the fourth (10.13 against 9.81 grey levels), and when the real frames stop the dream fades (the paddle found in .975 of the dreams at dreamed tick 4, in .113 at tick 8 and in none at tick 16): nothing in the scheme moves the state on; on the exam N does not predict (next-frame skill −.711 in the court and −1.530 in the discs), at its checkpoints in step as at its end.
- **The encoder as written:** the net run forward is no encoder when only its reverse was trained (the owner's question as written): from the down pass's state the up pass paints nothing of the world (next-frame skill −22.689 in the court); nor the other way round (S's weights read with the fast steps: next-frame skill −.333, the paddle held at dreamed tick 4 in .357 of the cases, with the down pass .549).
- **The net that sees:** the control is a weak world model too: the same net given real frames is above copy at the next frame of a new court (+.224), which is under what the last frame with its ball taken out scores with nothing predicted (+.289: in the court copy pays for the ball twice; the reader's find); its dream moves the paddle at three checkpoints of six (held at dreamed tick 4 in .549 of the cases over the six, a frame held still .406); it does not predict new discs (−.371); no arm paints the court's ball (4 pixels under a squared error).
- **What it means for the order of work:** a state can be had from the error alone, with no encoder weights and no frame as an input, and that state follows the world; it is an encoder, not yet a predictor: the scheme has no step forward in time, where vm-00140's net went from its own dreamed frames to the next one. Whether such a state holds for a whole life is open: with GELU it did not, and units that cannot shut are the likely remedy, not yet run for a life. For the owner's word: lives of 60k ticks with units that cannot shut (`--act leaky`), two runs an arm (N in both worlds twice and the control once in each: six lives, no new code, about an hour and a half; my recommendation: it says whether the scheme holds for a whole life); a way forward in time (the state corrected toward its own predicted frame inside the life, or a small step on the 768 numbers); the forward encoder taught to give the state the fast steps form; more than one tick to learn from and a vector a cell; a loss that pays for small things, and a floor for the court that does not pay for the ball twice.

**The order of work.**
1. The worlds to watch and the watching option: built and tested on 2026-11-26 (task 00132, `tests/test_watch.py`).
2. The contract, the exam and the measures, with the adapter for the four transformers and the floors: built on 2026-11-26 (`dev/wm_measures.py`, `tests/test_wm_measures.py`). DreamerV3's adapter is not written.
3. The lives that watch and the reference table: done on 2026-11-26 (vm-00119, above). One transformer set against the four on it: done on 2026-11-27 (vm-00120, above).
4. The changes, each judged on that table (the first done on 2026-11-27, vm-00121; the order is the owner's; they start from one transformer, `configs/W1_discs.json` and `configs/W1_breakout.json`; each on 1 to 2 seeds an arm first, by the owner's word of 2026-11-27):
   - **first, since 2026-11-29 (the owner, to my estimate): the precision of motion in the dream.** The target: a dreamed disc held as long as a ruler through the last two frames holds it (in px a tick: a heading off by .08, where every model is off by .30 to .39). vm-00137 (above) built the yardstick and found where the error enters; vm-00138 (above) put a loss on dreamed ticks in the code model, and on two seeds the food is now held for 9 dreamed ticks where the ruler holds it for 10 (the heading off by .18 to .22). The same in the universal model, without a gradient (vm-00139, above; dreamed steps in every replayed window, learned beside the real ones, 8 real ticks before 8 dreamed ones), did not transfer: the food is held for 7 and 5 ticks at best, and the longer window alone does as much. Next, for the owner's word: the dream fed back as the model predicts it (the predicted chances of a frame's values in place of decoded pixels), first without and then with the gradient through it; meanwhile a second run of the window of 16 a seed (the missing yardstick), the window of 16 with its copies and no dreamed step, and the window of 8 with twice the batch. A CNN in place of the transformer (vm-00140, above; the owner's idea of a net that only dreams, corrected by backprop) gave the finest heading so far in its control, a small CNN that sees: next from it, for the owner's word, the step's usual size held at the freeze and a frozen dream that holds on seed 2, the court, which part of the net does it, and what the universal model takes from it. Still open from before: two guards in the code model (the court, K = 16), a life without the loss given the same time, and the owner's decision whether moves come back. The items below stand as they were set; variety in the watched world is not what the heading needed (the gain does not stay with a life's own discs);
   - **the owner's time model (2026-11-30): one tick about 1 ms, the worlds far slower per tick.** vm-00141 (above) turned a dial (the disc world slowed 4 and 16 times): at 60k ticks both models' dreams hold a disc for far fewer ticks of equal distance, a rolled tick loses as much as before, and slowed 16 times a dream rolled on sharp frames has nowhere to keep a part of a pixel. The second run and the life of as much world time slowed 4 times are done (vm-00142, above): with a window over as much world time and a longer life the CNN dreams the food as in the world not slowed, with the window of 8 ticks it does not; one checkpoint is a sample, and a part of the heading's error is a drift tied to the moment of the life. Which window (vm-00143, above): 16 consecutive ticks do as well as 32 for the food; frames spread over as many ticks do not on the exam, where they lose the discs smaller than the life's own. The transformer slowed 4 times with a window of 16 ticks (vm-00144, above): no plateau in 240k ticks, 5.8 ticks of the food over its last quarter where the CNN has 8, the level not seen. Taken by the owner (2026-12-02, "#2 lets do that as well (480k ticks)"): the same life on another seed and twice as long (480k ticks), the next experiment. Proposed, for the owner's word: a faster model; the window of 32 ticks in the transformer; why the CNN is ahead in the same world; small or unseen sizes (a seed with small own discs, or more discs of many sizes); where between 8 and 16 frames the food comes level; memory in the CNN's update (does the shared drift go); the dial's next step; and, still, a dream that keeps a part of a pixel (the frame fed back soft with a loss on dreamed ticks in the CNN; the code model in the slowed world; the owner's movement vectors); a dream that does not roll a slow thing a tick at a time;
   - **the dream in the disc world:** training on the model's own dreamed frames (self-forcing; `lifetime.py` refuses it with the four transformers and runs it with one). Done as vm-00121 (above): it works where the life knows the things (the court's ball is held half as long again) and does not show on the disc world's exam, whose discs and dots are new to the life;
   - **the watched disc world:** new discs and new dots now and then, so that a life cannot learn its scene by heart. After vm-00121 this comes before anything else in the disc world: until then its exam measures the meeting with new things together with the dream. vm-00122 adds a reason: 140k more ticks of the same scene did nothing for new discs. Proposed, for the owner's word: with and without up to 3 dreamed steps;
   - **the window, then memory:** the model uses 2 to 4 of its 8 ticks. First the ball held longer by reading the whole window, then by carrying its course over more ticks than the window; then a gap that the discs and the ball pass behind (`online.blind`), with the three mechanisms of vm-00092 to vm-00094 tried again there;
   - **patch codes** in place of pixels predicted one by one (a guess, not yet tested in the universal model): the numbers it should move are the things held and the valid frames. A first look outside the universal model is vm-00134 (above): a transformer on a CNN's frame codes holds the court's ball in most dreams for 12 ticks against 9, and in the court fewer of its frames are exactly valid (.648 against .723 at dreamed tick 8). With the code rounded to a few levels (vm-00135, above) it holds the ball for 18 to 22 ticks and its frames are valid more often than the token model's (.820 and .918); in the disc world its dream is as good as the unrounded code's and cleaner, and the next frame is worse;
   - **an outside reference:** DreamerV3's world model through the same three calls.
5. Then the model's own moves again: measures 3 and 12, the acting rule, rehearsal; and vm-00114's lookahead again with `pair` (its dream was decoded with the expected value, which loses the ball).
