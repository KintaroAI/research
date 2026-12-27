# Protecting weights and sharing Transformer layers

**Working hypotheses 7 and 8 · 2026-12-27** · [Cortical columns](CORTICAL_COLUMNS.md) · [Local learning](LOCAL_LEARNING.md) · [Communication](COMMUNICATION.md) · [Toolbox](TOOLBOX.md#preserving-skills-in-shared-weights)

**Could one part of a Transformer keep a useful skill while another part learns a new way to use it?**
There are two independent decisions. Which connections become resistant to further learning? Which
intermediate results can other parts of the model read? We can test each separately and then combine them.
These are proposals. The interactive example uses untrained weights.

## Two kinds of plane

| What we put side by side | What one location holds | What another Transformer could do with it |
|---|---|---|
| Weights | A coefficient in a query, key, value, output or feedforward matrix | Inspect a connection and propose how strongly to protect it |
| Activations | A feature of a particular patch or token at one stage of processing | Read the same observation at several stages, select a region or send it to another branch |

Both planes can contain ordinary floating point numbers. The first persists across observations. The
second changes even when every weight is frozen. The proposed layout `[L1 output][L2 output]` describes
the second kind. It lets us try the routing idea without first learning how to interpret raw weights.

For an actual **weight plane**, start by displaying each matrix alongside its recent changes and
protection scores. Keep the identities of the matrices, heads and connected units. For example, we can
permute intermediate feedforward units and apply the matching permutation to the next matrix without
changing what the network computes. This rearranges the picture. A reader that depends on accidental
pixel neighbors could give a different answer for the same function. [Neural Functional Transformers][nft]
study how to process weights while respecting such symmetries.

## How a connection might lock

Think of a connection acquiring resistance after repeated evidence that it supports a useful prediction.
It keeps participating in every forward pass. A lock controls how much the optimizer can change it.
The analogy to a stable cortical response is a hypothesis. Stable behavior alone cannot tell us whether
individual connections have stopped changing.

There is an important distinction from [vm-00403][V403]. That experiment chose the 10% with the
largest current `abs(weight × loss gradient)` **to update**. A fresh random 10% retained more of the
old letter rule, 87.26% versus 77.64% at the last three Breakout exits. Here we would use a history of
earlier predictions to decide **which changes to resist**. A large error on an unfamiliar board is poor
evidence that the weights involved already hold a valuable skill.

### First test of protection

1. Start with [vm-00241][V241]. On successive A and Discs training windows, hold the predictor fixed
   and record each weight's mean absolute weight times loss gradient. Within each matrix, flag weights
   that repeatedly rank in the top tenth across windows. Keep evaluation examples out of this score.
2. Check the assumption before training. Perturb the flagged weights in a temporary copy, then perturb
   an equal number of randomly chosen weights in each matrix with the same total displacement. Repeat
   with several perturbations. If disrupting the flagged group costs no more old accuracy, drop this score.
3. On the same D stream, compare targeted protection, shuffled protection within each matrix, ordinary
   updates and a uniform slowdown matched to the targeted run's overall update size. Keep all weights
   active in prediction. Give every arm the same initial calibration and no further old examples.

For a soft lock, set protection to 0.9 on the selected weights and zero elsewhere. Compute the full
proposed AdamW change first, including momentum and weight decay. Scaling just the gradient can leave
movement through both mechanisms.

```text
applied change[i] = (1 − protection[i]) × proposed change[i]
```

A hard lock at 1 also pauses the corresponding optimizer state so that old momentum cannot build up
while the weight is frozen. The first test uses a known transition and a fixed score. It can tell us if
we found something worth protecting. It cannot demonstrate that the model knows when to lock itself.

**The first eight updates matter.** In [vm-00250][V250], ordinary training on D took A from 88.09%
to 10.27% in eight updates. A quarter learning rate kept A at 86.56% then, but only 7.72% by update 32.
Measure A, D, Discs and joint A/D accuracy at updates 0, 1, 4, 8, 16 and 32. Then compare retained A
at the same level of D accuracy. Record how long it took to get there. A model that never learns D
has failed the test even if it retains A perfectly.

If the score works, let connections earn protection during normal learning. One candidate is to accumulate
how often their actual updates helped lower loss across successive windows, following the idea behind
[Synaptic Intelligence][si]. Limit the protected fraction per matrix. Let stronger repeated evidence
displace weaker claims, and check whether a long absence alone erases a skill. This version needs no
world label. A key risk is that many individually small changes can still alter a shared computation.

## A plane of intermediate results

Give each layer a reserved region. Rows represent positions, such as a patch at a particular time.
Each entry below represents a vector of width `d`. The resulting plane has four rows and `5 × d`
floating point columns. Attention can read a vector at a time.

```text
             input     first block    branch A    branch B    reader
position 0     X₀          H₁₀          A₀          B₀          R₀
position 1     X₁          H₁₁          A₁          B₁          R₁
position 2     X₂          H₁₂          A₂          B₂          R₂
position 3     X₃          H₁₃          A₃          B₃          R₃
```

The familiar stack is a special case. Write each result into its own region and allow each block to
read only its predecessor. With dropout disabled, verify that outputs and gradients match the original
stack before changing any connections. To expose finer steps, give the two residuals separate regions.

```text
U₁ = X  + Attention₁(Norm₁(X))
H₁ = U₁ + FeedForward₁(Norm₂(U₁))
A  = Block₂ₐ(H₁)                 B = Block₂ᵦ(H₁)
R  = Reader(queries, visible regions of X, H₁, A and B)
```

Both second blocks can run in parallel once the first finishes. A reader can look at one position
through depth, a neighborhood across layers, or all published outputs of several Transformers.
Give it source, layer, time and patch identities. Project incompatible widths into a common width.
The reader can have its own queries and weights. It sees just the states the producers publish.

Putting everything side by side preserves the dependencies between computations. If every region must
run simultaneously, let each read the previous plane and write the next one. That adds a delay per
hop. Track the age of each value. In both versions, a forecast must have no path to a later observation
or a training target, including indirect paths through earlier computations.

With `L` visible layers and `N` positions, a reader with `N` queries needs `L × N²` attention scores
per head for the whole plane, or `L × N` for matching positions only. Letting every position in every
layer attend to every other one costs `L² × N²`. A dense implementation that masks scores after
computing them still pays the dense cost.

[OmniNet][omni] brings layer and position together in a sequence for another attention operation.
[Attention Residuals][attnres] learns to mix earlier outputs at the same position. In our own
[vm-00184][V184], a second Transformer could read another's forecast. The plane would also expose
intermediate features that might disappear from the final forecast.

### Try the interactive example

Open `~/data/research/visual-motor-agent/transformer-plane-v1.html` in a browser. It runs offline.

- Select **Parallel branches** and click a row in each second block. Both receive the same first
  block output. Their separate weights give them different responses.
- Select **Whole plane** and a reader row. Switch from **All positions** to **Same position only**.
  Each reader query now sees four source vectors instead of sixteen. Earlier layers may already
  have mixed information across positions.
- Set **Protection** to 100% and change the input. The proposed change to the first value matrix
  vanishes. Its output still responds to the new observation. The slider supplies the protection
  directly. No model learned it.

## Did the model forget or did it stop reading the right place?

First compare readers on the **same frozen predictor** after the drop in [vm-00250][V250]. Give one
only the final layer and the other all layers at the same position. Fit both on the same small, separate
set of A and D examples with equal parameter budgets and updates. This measures how easily a new reader
can recover each rule. It uses examples of both rules, so keep it separate from the no-replay test.

On held-out conflicts, the two histories end with the same letter grid but require different answers.
Replace an earlier layer's values with those from the other history while holding the final layer fixed.
Does the prediction follow the swap? Attention percentages alone cannot answer this.

Then keep an intact old path and train a parallel branch from a shared early layer. Compare the old
path in isolation with the deployed reader that can choose both. Preserve the original inputs,
normalization, earlier blocks and output head for the isolated check. Even adding a new key to the
attention softmax can change the old answer, so exclude the new branch entirely for that check.

| Observation | What to investigate next |
|---|---|
| Old path succeeds, shared reader fails | Selection or interference between the branches |
| Old path also fails | Verify the supposedly frozen path, its inputs and its state |
| Both keep A, neither learns D | Where to branch, and whether the shared features contain enough context |
| Shared reader keeps A and learns D | Remove or swap each branch to find out which computation is necessary |

[vm-00415][V415] shows why both outcomes matter. Freezing inherited weights after doubling depth
kept 176 of 180 first cursor clicks after Breakout, yet ball accuracy was 9.1% versus 37.3% with full
updates. A parallel branch gives us a way to inspect the old computation directly as the new one learns.

Measure the gap between the winning score and the runner-up as well as accuracy. In the separate
cursor task [vm-00481][V481], the old reversal still worked while its winning margins shrank by
roughly 80%. An apparent lock can hide growing interference.

[V184]: visual-motor-agent/00184-dual-rate/README.md
[V241]: visual-motor-agent/00241-discs/README.md
[V250]: visual-motor-agent/00250-third-rule/README.md
[V403]: visual-motor-agent/00403-salience/README.md
[V415]: visual-motor-agent/00415-growth-rates/README.md
[V481]: visual-motor-agent/00481-second-rule/README.md
[si]: https://proceedings.mlr.press/v70/zenke17a.html
[omni]: https://proceedings.mlr.press/v139/tay21b/tay21b.pdf#page=3
[attnres]: https://arxiv.org/abs/2603.15031
[nft]: https://arxiv.org/abs/2305.13546
