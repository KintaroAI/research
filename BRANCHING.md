# Branching, local prediction and long memory

**Working hypotheses 11 and 12 · 2026-12-27** · [Cortical columns](CORTICAL_COLUMNS.md) · [Sorting](THALAMUS.md) · [Teachers](MASKED_PREDICTION.md#a-student-and-two-teachers) · [Toolbox](TOOLBOX.md)

Imagine watching lightning in slow motion. A few branches advance, each exposing a few more choices.
An earlier event has already made some of those choices more likely. As a model of computation this
suggests a **branching pattern of activity over a network with lateral and feedback connections**.
Different paths can merge and reuse a skill.

Can the system discover short, useful computations, combine them on demand and protect them while
learning new combinations? The example below implements the local computations. Learning the wiring,
stable routes and different rates of change are open questions.

## Start with two neighbors

Open `~/data/research/column/neighbor-cells-v1.html` or run the [CPU checks](column/dev/README.md#neighboring-cells-and-dynamic-programming).
Each four-pixel texture competes for a place in a small dictionary. A local table learns the consequence
of two neighboring codes. One five-tile strip covers all four binary pairs. On a new 12-tile strip, the
same operation generates 11 results, then 10, and so on. It makes 66 predictions with four associations.

The inverse problem is where **dynamic programming** helps. Hide the first row and keep the next one.
Every partial reconstruction ending in the same code presents the same possibilities to its next
neighbor. Merge those alternatives into a count and pass it along. With XOR, both a row and its
complement fit perfectly. Reveal one tile and every other tile becomes recoverable. Break the chain
and the uncertainty reappears on the other side.

This suggests a development strategy as well. Keep the tasks with exact answers. Substitute one
learned part at a time and see which ability breaks first.

1. **Already checked** · Learn prototypes and local associations. Run exact messages over known links.
2. **Learn a branch** · Show XOR and XNOR in different episodes. Two ordered cues predict the rule.
   Give both orders the same final visible row. The same local pair now has opposite consequences.
   Test whether a cue can select a different table while leaving the other one intact.
3. **Learn the links** · Permute patch addresses once. Allow each cell a few candidate neighbors.
   Compare simultaneous similarity, lagged correlation and improvement in predicting the next tile.
   Hold out new rows. Check both recovered links and predictions.
4. **Move to text** · Replace deterministic consequences with next-character distributions. Keep a
   short list of possible contexts per position. Merge two contexts only when they support the same
   continuation distribution on unseen text. The exact two-count shortcut has no guarantee here.

There is a trap in step 3. With independent fair input bits, XOR is independent of **each parent
alone**. A sorter based only on pairwise correlation of one parent with the result has no population
signal. A candidate pair can still predict the output exactly. Include an easier copy rule to check
the sorter before asking it to discover this interaction.

## What a branch needs

Open `~/data/research/visual-motor-agent/branching-memory-v1.html`. Reverse the earlier cues,
then lengthen the delay. The demonstration uses hand-set preferences. The proposed network would
learn which earlier winners prepare each successor.

| Lifetime | Local operation | Check |
|---|---|---|
| One decision | Each reached neighborhood scores the current input. A small number of winners send messages onward. | Record candidates scored, winners used and parameters updated separately. |
| A few ticks | Earlier winners and feedback leave a decaying bias on likely successors. | Swap just the bias between two histories with identical endings. Does the choice follow it? |
| Many visits | Keep connections that repeatedly improve a local forecast. Let groups with similar inputs or consequences become neighbors. | Shuffle the neighbors while preserving degree and compute. Measure loss of useful behavior. |
| A branch's lifetime | New branches adapt quickly. Reliable ones change more slowly. Pause private optimizer state, decay and averaging while idle. | Test the original path alone, then with the current router and shared visual system. |

[F101](llm-fundamentals/00101-frozen-tree/README.md) compared two levels with four
leaves against a flat four-way choice. Start from two specialists. Freeze them as
detectors and give each two copies that compete for updates. In the spelling test
even identical siblings specialized. Letting all four compete directly won both
orders and stored two fewer models. [F102](llm-fundamentals/00102-flexible-routing/README.md)
then replaced the parent Transformers at inference with a character table.
Opening both pairs on uncertain inputs saved 37% of prefix forecasts with
similar average quality. [F103](llm-fundamentals/00103-writing-tree/README.md)
then grew much smaller writers on one source. All four wrote, but only one
child per pair beat its sibling on the continuations it won. Reconsidering
every character gave only three understandable thoughts in 100 samples.
[F104](llm-fundamentals/00104-writing-together/README.md)
found that calibration recovered most of the averaging advantage. Passing
the frozen parent's final hidden state to each child improved prediction
mainly inside words. The [earlier cue test is paused](DECISIONS.md#pause-shakespeare-parent-messages).
The two-source learning test from F102 remains open.

Allow a new connection to start as a candidate before retiring an old one. Two alternatives
that take turns may rarely fire together, so also compare their predictions on the same inputs.
Record the change in the old skill after each switch and the time to acquire the new skill.

Three observations motivate this design.

- In [Column 00016][C16], eight local cells feeding a combination cell reached 0.993 normalized mutual
  information on one clustering problem, versus 0.500 for a single cell. Reducing each local output
  from four values to two collapsed the score to zero. A narrow message can discard essential information.
- [Sorter 00028][S28] produced two substantial levels of predictors by putting their outputs back
  on the sorted plane. A reliable third level proved difficult.
- In [vm-00269][V269], a spare output branch and a learned initial state reached 100% joint accuracy
  across cue orders and rules. Clearing only that state at evaluation dropped the result to 31.40%.
  The opening marker and recruitment opportunity were supplied. Autonomous branching remains untested.

[Active dendrites in artificial networks][dendrites] offer a related example of context-dependent
sparse activation. Their continual learning test used context prototypes. Our harder question is whether
local transitions can supply context. [Human development and pruning](BRAIN.md#when-connections-mature)
motivate varying plasticity with experience. They give no specific update schedule.

## When can we remove or share a predictor?

**Proposed 27 December 2026.** A growing network needs a way to simplify itself.
Try each change on a temporary copy. Start from the same stream position and
preserve the old weights, routes and optimizer states until the change survives
both frozen tests and further learning. Score the whole network on the same
future observations, including rare situations where the candidate used to win.

### Bypass a node after pruning

Suppose a weak sibling is removed. The remaining path runs from A through B to C,
where C splits again. Compare the original tree, the pruned tree with B in place
and the same pruned tree with a direct A to C connection. This separates the cost
of losing the sibling from the value of B. A rarely selected sibling might be the
only one that remembers a rare case. First mask it and check those returns.

With one destination B cannot choose between children, but it might still reject
a poor match, change a message, carry history or decide whether C may learn.
Record its output, downstream routes, rejected inputs, forecast error and updates.
Test an exact bypass first if B only forwards the input. Otherwise try retaining
just its decision or state. If bypass hurts only after learning resumes, B may
be protecting C from the wrong updates. Charge for memory, computation and time.

### Share one Transformer between branches

Two nodes reached together often could be doing the same work, or complementary
work. Log eligibility, actual participation, inputs, predictions and updates
separately. Check both conditional coactivation rates and compare with shuffled
timings preserving frequency and common upstream gates. A hard choice between
siblings makes simultaneous wins impossible. Probe both on the same prefixes
and include cases where only one would normally participate.

First replace both calls with one existing frozen Transformer, trying each direction.
Keep the routing decisions fixed for that check. Then let routes change. Compare
with the two original predictors and an equally frequent unrelated pair. If
neither substitution works, test whether one smaller shared predictor can learn
both outputs, with separate context per path if needed. A shared Transformer
saves parameter memory. It saves a forward pass only when both calls can reuse
the same result on matching inputs and state.

Finally alternate updates arriving from each branch. Measure old and rare skills
after learning through the other branch. Check for conflicting gradients, duplicate
updates and cycles in the graph. Prefer one shared node only if both branches keep
their skills within the declared quality margin and measurable costs fall. Keep a
way to split the node again if interference appears.

## How slow is a year?

A slow copy follows the fast weights by a fraction α on each eligible update. After N such updates,
the direct coefficient of the starting weights is `(1 − α)ᴺ`. For a desired fraction r use
`α = −expm1(log(r) / N)`. This is an averaging rate. Adam's learning rate and a teacher's influence
on the loss are separate controls.

For illustration, take one potential update per second, 16 hours a day, 365 days per year and a
five-year half-life. Count actual writes to the branch.

| Share of updates reaching the slow copy | Updates in five years | Fraction transferred per eligible update |
|---:|---:|---:|
| 100% | 105,120,000 | 6.59 × 10⁻⁹ |
| 10% | 10,512,000 | 6.59 × 10⁻⁸ |
| 1% | 1,051,200 | 6.59 × 10⁻⁷ |

At the 10% setting, averaging on every tick instead would leave only **0.098%** of the initial
coefficient. Conversely, 2,000 eligible updates at that rate absorb only **0.0132%** of a sustained
change. A newborn branch could spend most of its life near its random initialization. Small individual
changes can also round away. Accumulate them in higher precision and check actual displacement.

**Let each branch mature on its own clock.** First copy its fast weights directly. Once it has learned
a useful prediction, take a snapshot and gradually reduce the transfer fraction as successful visits
accumulate. Compare with a constant rate matched for the product of the retention factors after that
snapshot. A new branch remains fast even when the rest of the network is old.

In [vm-00193][V193], an average with a 100k-update half-life still gave 19% direct weight to random
initialization after 239,938 updates. [Ramp in vm-00432][V432] increased the disagreement penalty
while the teacher kept following at 0.01% per update. Changing the following rate itself is a distinct
test. To estimate a **skill's** lifetime, measure accuracy and recovery after increasing numbers of
interfering updates. An averaging formula alone cannot predict years of retained behavior.

## When the shared visual code moves

In [vm-00194][V194], keeping the old encoder and Transformer while substituting only the decoder
from 20k ticks into the next world reduced old ball accuracy from 84.90% to 0.25%. This demonstrates
incompatibility. In [vm-00477][V477], old control accuracy reached zero after 2,000 updates even
with vision frozen. Updating only the last visual projection alongside the predictor gave the same
outcome. That projection already used [one hundredth of the predictor's initial rate][rates].
The decoder stayed fixed and the predictor was convolutional.

Extend the [deferred comparison][vision] with one slower arm. Start from one competent snapshot.
Keep the predictor's update rule fixed and compare frozen vision, 1% of the usual vision rate and
the usual rate. Use the same examples, optimizer histories and gradient paths. Test before the first
return update. Cross all eight old/new encoder, predictor and decoder combinations with the original
route forced. Then allow the current router to choose. A successful slowdown preserves more of the
old behavior at comparable new-world accuracy. Check the cost of learning unfamiliar visual details.

## From 200 experts to 20,000

For a language test, share embeddings, causal attention and the output head. Put the competition in
one feedforward layer. Each small expert reads a context vector and contributes a vector back. If an
expert is a whole independent language model, it must also learn token representations, context and
the output distribution from its own limited practice.

The [Tiny Shakespeare baseline][F1] has 1,115,394 characters. Its [90% split][split] leaves 1,003,854
training characters. With balanced selection, one pass gives roughly the following practice per expert.

| Experts | Hidden units per expert | Experts used per character | Active hidden units | Assignments per expert |
|---:|---:|---:|---:|---:|
| 200 | 100 | 2 | 200 | 10,039 |
| 20,000 | 1 | 2 | 2 | 100 |
| 20,000 | 1 | 200 | 200 | 10,039 |

Compare the first and last rows. At width 128, both banks have **5.12 million** input and output
weights, excluding biases and routing. Both touch 51,200 of those weights per character. Routing
and memory access can dominate actual time. Measure them. The middle row shows what happens if
we shrink the active computation by a factor of 100 at the same time.

[PEER][peer] tried over a million single-unit experts in a shared Transformer. Its results support
the feasibility of fine-grained selection at much larger training budgets. [TinyStories][stories]
shows that small models can generate connected stories on that distribution. In our own
[Fundamentals 00016][F16], a model trained only on TinyStories reached perplexity 7.7 there and
2,237 on Shakespeare. That measures a domain gap. No prior Shakespeare skill was established.

**Smallest useful comparison.** Start at one tenth of the expert counts with matching active units
and a dense control. Use one byte vocabulary and identical text order. Learn Shakespeare first.
Then train only on TinyStories, with no domain ID or Shakespeare replay. Measure held-out bits per
byte on both before the switch and throughout the second phase. Compare to a fresh TinyStories learner.
Check story consistency on fixed prompts, the share of idle experts and the overlap of the routes
used by the two corpora. Replay original routes at evaluation with weights frozen. If the model can
learn both but access fails, change the router before growing the expert bank.

[C16]: column/00016-receptive-fields/README.md
[S28]: thalamus-sorter/00028-codes-on-the-plane/README.md
[V193]: visual-motor-agent/00193-cadence/README.md
[V194]: visual-motor-agent/00194-parts/README.md
[V269]: visual-motor-agent/00269-start/README.md
[V432]: visual-motor-agent/00432-long-teachers/README.md
[V477]: visual-motor-agent/00477-control-switch/README.md
[rates]: visual-motor-agent/dev/navjoint.py
[vision]: visual-motor-agent/ARCHITECTURE.md#deferred-test-of-forgetting-with-frozen-and-live-vision-2026-12-20
[F1]: llm-fundamentals/00001-karpathy-gpt-local/README.md
[split]: llm-fundamentals/00001-karpathy-gpt-local/src/train.py
[F16]: llm-fundamentals/00016-held-out-domain-perplexity/README.md
[dendrites]: https://arxiv.org/pdf/2201.00042#page=10
[peer]: https://arxiv.org/pdf/2407.04153#page=6
[stories]: https://arxiv.org/abs/2305.07759
