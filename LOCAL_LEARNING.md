# Local learning, competition and reward

**Working hypothesis 4 · 2026-12-27** · [Brain map](BRAIN.md#plasticity-and-consolidation) · [Cortical columns](CORTICAL_COLUMNS.md) · [Toolbox](TOOLBOX.md#local-losses-between-modules)

**How much can a network learn if each connection changes using only signals available where it lives?**

Two neighboring neurons fired shortly before a cursor reached food. One helped move the cursor toward
the food. The other pushed slightly away. Both were active. Both received the same news about food.
What could tell their connections to change in different directions?

## The proposed mechanism

Small groups compete for the opportunity to fire, influence other groups and strengthen their connections.
Frequent winners spend resources and become temporarily less competitive. Each connection keeps a short
record of activity at its two ends. Food or another important outcome can change how much of that recent
activity leaves a lasting trace. Repeating these local interactions could organize a large network without
any part having to inspect the whole network or run a backward pass through it.

The simplest version needs only local activity, competition and a shared signal when food arrives.
A stronger version lets circuits send back specific information about what went wrong. We can test
which tasks need the extra information.

### How local is local?

- **At a synapse**, the receiving side can respond to transmitter release, nearby electrical and chemical
  activity and its own recent history. In mouse motor cortex, activity at neighboring synapses predicted
  strengthening on one set of dendritic branches. On another set, coincidence with the cell's own spikes
  mattered more. A single neuron can support several learning rules. [Wright et al.][branches]
- **Within a group**, activating one neuron in mouse visual cortex tended to suppress neighbors with
  similar preferences more strongly than others. Competition can favor a less redundant representation.
  [Chettih and Harvey][competition]
- **Across areas**, a long axon can bring distant information directly to a local branch. In mice,
  feedback from a higher visual area could recruit individual branches of cells in primary visual
  cortex. Chemical messengers such as dopamine can also reach nearby receptors through diffusion.
  [Fişek et al.][feedback] · [Dopamine transmission review][diffusion]

So the useful constraint is **which signals can reach the connection when it changes**. A connection
can receive information about the whole animal's success through a very small number of inputs.

## How far can attention reach?

The [similarity hypothesis](THALAMUS.md#attention-by-similarity) gives each neighborhood a cue to look
for. Imagine looking for a moving disc. Many groups receive a hint about its direction. Each group
compares only the motion in its own patch. Several patches can respond, and another group can compare
their reports. A widely distributed search can emerge from many small comparisons.

In macaque visual cortex, when two stimuli occupied a cell's receptive field, directing attention to one
shifted the response toward what that stimulus produced alone. This supports attention biasing local
competition. It leaves open how the bias was computed. [Reynolds et al.][attention]

In a [Transformer][transformer], the learned projections produce a query, key and value at each position.
The attention pattern determines which keys each query can compare. Three design decisions are independent.

| Decision | A local design for our models |
|---|---|
| Who can exchange information? | A patch reads nearby patches and a few connected groups farther away. Several passes can carry information farther. |
| Who shares parameters? | Each group can learn its own projections. Alternatively, all groups can reuse one set of projections while still reading only neighbors. |
| Who can teach a connection? | Each group can update from local activity or prediction errors. An ordinary network with a [local attention window][windows] can still train by end-to-end backpropagation. |

The query, key and value analogy describes possible jobs for signals. Seeing attention in a biological
circuit gives us no evidence that it forms these particular matrices.

The [Transformer plane](TRANSFORMER_PLANE.md#a-plane-of-intermediate-results) makes the reach of
attention explicit. We can vary which layers and neighboring positions a reader sees independently
of which connections are [protected from change](TRANSFORMER_PLANE.md#how-a-connection-might-lock).

## What changes when food arrives?

| Process | Evidence | Possible role in the model |
|---|---|---|
| Energy supply | Active nerve terminals increase production of ATP, the fuel for cellular work. Recycling the packets used to release transmitter consumes much of that energy. [Rangaraju et al.][fuel] | Limit sustained activity and let the budget recover. |
| Competition for lasting changes | In mouse hippocampal tissue, nearby synapses could help one another sustain strengthening or compete when stimulated close together in time. The proposed shared resource was material for maintaining plasticity. [Govindarajan et al.][resources] | Give a local group a budget for how much change it can keep. This is distinct from how often it fires. |
| Nutritional state | In rats, insulin could enhance dopamine release in the striatum. Interfering with insulin locally affected learned flavor preference. In mice, some feeding circuits reacted to food before the first bite. [Stouffer et al.][insulin] · [Chen et al.][food] | Let hunger change the value of a food cue. Test this separately from the arrival of calories. |
| Unexpected outcome | In monkeys, some dopamine neurons responded less as reward became predictable. Activity dipped when an expected reward failed to arrive. [Hollerman and Schultz][expectation] | Compare a pulse for every success with a signed signal for outcomes better or worse than expected. |
| Recent participation | In one mouse striatum experiment, dopamine selectively strengthened connections active about two seconds earlier among the delays tested. [Shindou et al.][eligibility] | Keep a fading record at each connection so a shared signal changes only recently involved connections. The useful delay depends on the task. |

One way to formalize the last idea is a [three-factor learning rule][threefactor]. Activity at the sending
and receiving ends sets a temporary trace. A third signal can turn that trace into a lasting change. A positive pulse
applied to two equally positive traces still credits both. That leaves the opening puzzle unresolved.

## Where error correction fits

There is direct evidence for error correction in the brain. The open question is how a particular
connection gets information about its contribution to an error.

In a mouse experiment, researchers assigned two intermingled groups of cortical neurons opposite roles
in rotating a pattern toward a target. As performance changed, the relationship between activity in
dendrites and the cell body changed in opposite directions for the two groups. Disrupting these signals
impaired learning. **One goal produced different signals at neighboring cells.** The experiment leaves
open exactly how each synapse used those signals. [Francioni et al.][credit]

In an eye movement task, cerebellar signals reflected errors both when the reflex needed to grow and
when it needed to shrink. Experimentally mimicking the signal in mice could teach an increase under
the tested conditions. The corresponding attempt to teach a decrease failed. A circuit can detect an
error and still regulate whether learning follows. [Kimpo et al.][correction]

Neither finding requires a single loss for the entire brain. How closely biological feedback approximates
the gradients used in backpropagation remains an active research question. [Lillicrap et al.][backprop]

## What we have tried

The clearest comparison comes from [Column 00003][C3]. Four outputs competed on signals whose categories
were defined by how the inputs changed together. Both methods distributed wins almost perfectly evenly.

| Information available to the cell | Winner entropy | Agreement with the four categories |
|---|---:|---:|
| Current input only | 1.000 | 0.001 |
| Recent co-variation | 1.000 | 0.965 |

Winner entropy measures how evenly the four units won. Agreement is normalized mutual information,
where 1 means that the winner identifies the category perfectly in this test. **Balanced participation
alone told us almost nothing about what was learned.**

- [Column 00001][C1] moved the winning prototype toward the input, slowed frequent winners and recruited
  the least-used unit for weak matches. The cell compared usage across all its outputs. Calling that
  local assumes a circuit that can compare those outputs.
- [Column 00008][C8] found that after learning B, agreement on A fell from 0.857 to 0.289. Four prototypes
  served two tasks with four clusters each. Local updates can still overwrite old skills.
- [Sorter 00023][S23] continued ordinary unsupervised learning and added a decaying trace of past winner
  updates. Collections per 100,000 ticks fell from 88 without traces to 56 with collection reward and
  57 with additional distance feedback. This particular reward rule failed to improve foraging.
- [Visual motor 00038][V38] gave each of two stacked Transformers its own next-letter loss. Best
  validation loss averaged 1.593 nats per letter, between a frozen lower model at 1.623 and end-to-end
  training at 1.550. Lower is better. These local losses still used backpropagation inside each model.

## Same inputs, opposite rewards

**Proposed test, unrun.** Can a shared food signal teach a useful choice after local competition has
organized the inputs?

1. Let small competing groups learn two repeating visual cues among distractors. Measure how well the
   winners distinguish fresh examples of the cues. Freeze those groups for the first test so we can
   isolate learning at their connections to two competing actions, Left and Right.
2. Give identical copies the same practice sequence with all four cue and action pairs equally frequent.
   Force the action during practice so the copies cannot change the examples they see. For one copy,
   food follows Left on the first cue and Right on the second. Reverse the payoff for the other copy.
   Delay food by several ticks, before the next trial. Both copies get the same total food. Keep the
   food signal out of the next visual input.
3. Keep ordinary local learning and the same activity limits in every copy. Each cue-to-action connection
   keeps a fading trace of joint activity. On a food pulse, give it an extra increase proportional to that
   trace, within fixed weight bounds. Compare with the extra increase disabled and with the same number
   of food pulses shuffled across trials. Clear traces between trials.
4. Freeze learning, remove rewards and let the copies choose freely on new examples. Score each cue
   separately. Check whether the copies learned opposite choices. Measure winner balance separately.

Without information about which action paid off, identical learners seeing identical events have no basis
for choosing opposite rules. The interesting result would be reliable opposite choices from just a delayed
pulse and local traces.

Then return to the opening puzzle. Give two groups identical activity during practice, with one group's
output disconnected from the movement. A rule that sees only joint activity and the same reward pulse
must credit both equally.

### Can a cell discover its own influence?

Release the forced actions. Give each group small independent random increases and decreases in activity.
Let each remember the direction of its own change. On repeated examples of the same cue, does food
arrive more often when that group is a little more active? The disconnected group should find no
consistent relationship. The connected group can discover one if its fluctuations sometimes change
the action. On separate probes, briefly silence each group and measure the effect on movement to check
the estimate. This is an engineering use of [perturbation learning, explored in a model of birdsong][noise].
It gives variation in the winners a second possible job alongside recovery.

[branches]: https://pubmed.ncbi.nlm.nih.gov/40245144/
[competition]: https://pubmed.ncbi.nlm.nih.gov/30842660/
[feedback]: https://pubmed.ncbi.nlm.nih.gov/37138089/
[diffusion]: https://pubmed.ncbi.nlm.nih.gov/33837376/
[attention]: https://pubmed.ncbi.nlm.nih.gov/10024360/
[transformer]: https://arxiv.org/abs/1706.03762
[windows]: https://arxiv.org/abs/2004.05150
[fuel]: https://pubmed.ncbi.nlm.nih.gov/24529383/
[resources]: https://pubmed.ncbi.nlm.nih.gov/21220104/
[insulin]: https://pubmed.ncbi.nlm.nih.gov/26503322/
[food]: https://pubmed.ncbi.nlm.nih.gov/25703096/
[expectation]: https://pubmed.ncbi.nlm.nih.gov/10195164/
[eligibility]: https://pubmed.ncbi.nlm.nih.gov/29603470/
[threefactor]: https://pmc.ncbi.nlm.nih.gov/articles/PMC4717313/
[credit]: https://pubmed.ncbi.nlm.nih.gov/41741650/
[correction]: https://pubmed.ncbi.nlm.nih.gov/24755290/
[backprop]: https://pubmed.ncbi.nlm.nih.gov/32303713/
[noise]: https://pubmed.ncbi.nlm.nih.gov/17652414/
[C1]: column/00001-soft-wta-cell/README.md
[C3]: column/00003-sqm-benchmark/README.md
[C8]: column/00008-catastrophic-forgetting/README.md
[S23]: thalamus-sorter/00023-hierarchy/README.md
[V38]: visual-motor-agent/00038-local-learning-stack/README.md
