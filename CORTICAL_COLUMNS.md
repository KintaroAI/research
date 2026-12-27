# Cortical columns, competition and recovery

**Working hypothesis 1 · 2026-12-26** · [Brain map](BRAIN.md#cortex-and-sequence) · [Toolbox](TOOLBOX.md#clustering-and-local-competition)

**Can a network learn a recognizable pattern for each input while letting different members of the pattern
take turns doing the work?** If it can, familiar inputs could keep their meaning while rarely used parts of the
network get an opportunity to learn.

## The proposed mechanism

This is the research idea as proposed, including the parts that remain speculative.

1. **Competition creates a fingerprint.** A stimulus initially excites several candidates. Local interactions
   amplify some responses and suppress others. The pattern across many neighborhoods identifies the input.
   Two related inputs can share some winners.
2. **Activity costs something.** A winner spends a limited resource. While it suppresses its neighbors, they
   have time to recover. If its advantage shrinks enough, a rested neighbor can take over. In this sense local
   competition could also help the group sustain activity.
3. **Useful connections earn something back.** A neuron that fires shortly before another may have helped
   recruit it. The proposal is that successful recruitment helps the sender recover resources or strengthens
   that pathway, giving the sender a reason to participate in useful sequences.
4. **Repeated use organizes the network.** No one assigns a column to a category. Repeated sequences reinforce
   some collaborations until the network reliably settles into a familiar pattern. Small disturbances fade.
   A large enough change in the input can move activity to a different pattern.
5. **Survival could shape the organization.** Chronic overuse might damage a unit. Prolonged silence might
   also carry a cost. If both occur, the network would benefit from distributing work while preserving useful
   specializations. Whether this explains competition in mature cortex is an open question.

The interesting tension is between **rotation** and **stability**. Imagine that the same picture repeatedly
activates groups A, B and C. On the next presentation D replaces a tired C. If the prediction stays correct
and the original group returns after rest, the network may have several ways to represent the same picture.
If each replacement changes the answer, the competition may be interfering with recognition.

This poses a problem for [a thalamus that groups signals by co-firing](THALAMUS.md#when-columns-take-turns).
If C and D always take turns, the sorter never sees them fire together. What else could tell it they play a similar role?

Here a **column** is a candidate local processing unit in our model. A biological column describes an organization
across cortical depth. An **ensemble** is a set of neurons active together and can cross anatomical boundaries.
The fingerprint idea concerns ensembles. Evidence about individual synapses or neurons alone cannot tell us
whether an entire column competes or tires as a unit. [Comparative review of columns][columns]

## What could the competition be for?

| Candidate | What one winner gains | What would distinguish it |
|---|---|---|
| Input or influence | More effect on the next population's response | Briefly suppress the winner with learning off. Does another member carry the same information? |
| Learning opportunities | More updates on desirable examples | Hold predictions fixed and change only who receives the update. Test the former losers on their own. |
| Readiness to fire again | A temporary advantage that declines with use and returns with rest | Vary the pause before showing the same input. Look for recovery without retraining. |
| Metabolic resources or survival support | More access to something needed to maintain a cell or connection | Identify the resource and measure it independently of firing. A count of wins alone cannot establish this. |

The GAN analogy captures competition as a source of learning pressure. In a [generative adversarial network][gan],
one model tries to fool another that learns to detect its samples. Here the candidates could all share the same
prediction objective. They compete for influence and practice. **Competitive learning with local inhibition**
is the closer description of that arrangement.

The [local learning hypothesis](LOCAL_LEARNING.md) asks whether competition can also tell a connection
which changes to keep. Two groups can share work equally well and learn very different things.

The [branching hypothesis](BRANCHING.md#what-a-branch-needs) asks which local winners get to activate
the next competition, how earlier cues prepare them and when a successful pathway should slow its updates.

## What biology supports

### Can activity settle into a sparse pattern?

- **Selective responses and suppression.** In awake macaques viewing natural images, only a small fraction of
  the measured superficial visual neurons responded strongly to each image. In a separate mouse experiment,
  stimulating one visual neuron tended to suppress other neurons with similar tuning. These are different
  observations. A weak response can also mean the input never excited the cell.
  [Macaque population imaging][sparse] · [Mouse perturbation][competition]
- **Self-organization and recall.** In developing ferrets, patterns of spontaneous cortical activity predicted
  aspects of the later visual map. In awake mice, researchers repeatedly activated selected neurons together.
  Later, stimulating one member could recall an experimentally formed ensemble. This is a useful example of
  recovering a group from a partial cue. The experimenters chose the initial group.
  [Ferret development][development] · [Mouse ensemble recall][recall]
- **Adaptation and recovery.** In ferret visual cortex slices, prolonged firing could lower a cell's subsequent
  responsiveness. In a whisker pathway, repeated stimulation temporarily weakened input from thalamus to cortex.
  In the first case the cell became less excitable. In the second, an incoming connection became less effective.
  Both can look like a tired winner. [Cellular adaptation][intrinsic] · [Synaptic depression][depression]
- **Limits of lock-in.** Human binocular rivalry gives an example where perception alternates under unchanged
  competing inputs. Both adaptation and noise matter. Over a different timescale, mouse visual responses to
  repeated natural movies drifted more across days than responses to gratings. A persistent external change
  is therefore one possible cause of a switch among several.
  [Human rivalry][rivalry] · [Longitudinal mouse imaging][drift]

### Does a downstream spike give the sender anything back?

**There is a real return signal in some circuits.** The resource being recycled and the signal controlling the
recycling are different things. Suppose neuron A sends a signal to B.

| What happens | Evidence | What this means for the hypothesis |
|---|---|---|
| A spends energy | Active nerve terminals increase local production of ATP, the cell's usable energy supply, through glycolysis and mitochondrial metabolism. [Rangaraju et al.][atp] | A can replenish its own energy in response to activity. |
| A replenishes transmitter | In glutamatergic circuits, support cells called astrocytes help recycle material needed to sustain neurotransmitter release. [Tani et al.][glutamate] | Reusing transmitter material is a separate process from replenishing ATP. |
| B can signal back to A | In cultured rat hippocampal neurons, postsynaptic receptor activation generated a nitric oxide signal that regulated the sender's recycling of vesicles, the packets that carry transmitter. A related mechanism aided membrane retrieval at a specialized auditory synapse. [Micheva et al.][retrograde] · [Eguchi et al.][calyx] | This is the closest biological parallel to the proposed return. Neither study established an energy payment conditional on A causing B to spike. |
| The connection can change | Spike order can affect subsequent connection strength. Firing rate, other inputs and the state of the receiving cell also matter. [Timing-dependent plasticity review][stdp] | A short delay gives a clue to influence. A and B could also be responding to a third cell. |

A useful counterexample comes from [hippocampal slices][timing]. Pairing presynaptic stimulation with separately
evoked postsynaptic spikes could increase later release probability even when glutamate signaling was blocked.
The timing rule could strengthen a link even though the sender had not triggered the spike.

For software, keep two possible rewards separate. A temporary **refund** reduces fatigue after a useful
contribution. A durable **change in connection strength** makes a useful sequence easier to repeat after rest.
A refund large enough to cancel the entire cost of firing could let one winner monopolize the signal.

### Can a neuron die from doing too little or too much?

**Prolonged inactivity can be lethal in particular cells.** A neuron that sits out one pattern might be active
in another. Silence during a recording, losing a connection and death of the cell are distinct observations.

| Situation | What was observed |
|---|---|
| Developing cortex | In developing cortical cultures, silent neurons were more likely to die. In young mice, input from excitatory pyramidal cells influenced which inhibitory interneurons survived during a limited period. [Cultures][cultures] · [Developing mice][young] |
| Adult visual cortex | After loss of visual input in adult mice, some cells recovered activity over the next few days and others had no detectable activity. A missing activity signal alone does not establish death. [Barnes et al.][barnes] |
| Prolonged experimental silencing | In adult mice, silencing vulnerable layer II cells in the entorhinal cortex caused axon damage and cell death. Nearby regions were more resistant. When researchers blocked transmitter release in selected cells, suppressing activity across the region spared their axons, consistent with competition. The same intervention failed to prevent cell loss after targeted electrical silencing. [Zhao et al.][zhao] |
| Loss of a connection | Individual synaptic contacts can appear and disappear on a surviving neuron's branches. [Longitudinal mouse study][pruning] |
| High activity | After an increase in visual drive, neurons in young rats could return toward their earlier firing rates. Pathological overactivation of glutamate receptors can overload cells with calcium and kill them, a process called excitotoxicity. Ordinary frequent firing alone is insufficient evidence of injury. [Activity regulation][homeostasis] · [Cell death review][injury] |

These findings give us no general inactivity deadline or safe spike quota for human cortical columns.
For the model, reversible fatigue and recovery are the simplest first comparison. Permanent removal or
replacement of an unused unit would also erase any rare skill it still carries.

## What we have already tested

The closest experiments used different units of competition. Selecting one output inside a column, selecting
several columns and selecting a whole Transformer can give different results.

| Experiment | What happened | What it tells us |
|---|---|---|
| [Column 00003](column/00003-sqm-benchmark/README.md) and [00008](column/00008-catastrophic-forgetting/README.md) | On simple clusters, winner consistency reached 99.3%. In a separate task switch, agreement with the old categories fell from 0.857 to 0.289 on a normalized information measure. It reached 1.000 after 500 retraining frames. | Stable categories on one stream can coexist with forgetting. Recovery through practice differs from spontaneous recovery after rest. |
| [Sorter 23](thalamus-sorter/00023-hierarchy/README.md) | Winners accumulated tiredness and losers recovered. In the rate sweep, XOR correlation went from 0.58 with fatigue off to 0.66 at rate 0.001 and 0.44 at 0.1. A separate zero-learning control reached 0.67 versus 0.64 trained. | Fatigue changed the dynamics. The score alone could be achieved by random features, so it cannot demonstrate learned organization. |
| [Sorter 25](thalamus-sorter/00025-patch-column-diagnostic/README.md) and [27](thalamus-sorter/00027-homeostatic-fatigue-column/README.md) | With learning still on, replaying 5,000 identical crop positions reproduced 65.7% of default winners and 63.4% with adaptive thresholds. In a separate five-active-output comparison, increasing fatigue from 0 to 1 reduced the most frequent winner's average share per patch from 17.5% to 13.5%. | We measured changes in individual winners. The first test mixed ongoing learning with changes in temporary state. Neither result tells us whether the collective fingerprint remained useful. |
| [Visual motor 206](visual-motor-agent/00206-sparse-routing/README.md) | A fixed projection chose 32 of 320 bits per tile. On tiles with contrast, neighboring moments shared 77.67% of winners, different trajectories in the same world 40.41%, and different worlds 17.23%. | A fingerprint can carry similarity even before learning. A fixed random projection is an important baseline. |
| [Visual motor 202](visual-motor-agent/00202-energy/README.md) and [266](visual-motor-agent/00266-loop/README.md) | Fatigue alone left one of two halves in control. Guaranteed practice plus fatigue separated them. An initial period of joint training also worked. In a four-branch model, fatigue spread first choices, yet two branches still carried 96.5% of the correction weight. | A change of leader may leave most of the computation in the same hands. Track influence and learning separately. |

We can reuse the [column implementation](thalamus-sorter/dev/conscience_homeostatic_fatigue_column.py), which
already separates fast fatigue from a slower adjustment for long-term usage. Setting its learning probability
to zero freezes prototype learning but still updates both fatigue and the slow thresholds. A test isolating
fast fatigue must hold the slow thresholds fixed separately. The [expert shuffle test](visual-motor-agent/00211-correction/README.md)
offers a way to check whether the identity of the winners affects the output.

## The missing test

**Does a learned fingerprint return after its usual winners have rested?** Start with a familiar input and
a second input that usually evokes a different response. Save the entire initial state. Freeze learned weights,
prototypes and slow usage thresholds. Let only the specified fast processes run.

| Comparison | Change just one thing | What to look for |
|---|---|---|
| Spontaneous rotation | Hold the input fixed. Compare fatigue enabled and disabled with identical initial state and matched randomness. | Do rested alternatives take over more often with fatigue? Does the task answer survive the handoff? |
| Recovery | Pause two copies for the same duration with the input history preserved. Let fatigue decay in one and hold it fixed in the other. Repeat for several pause lengths, then present the same cue. | Does rest restore the original set more often when recovery is allowed? |
| Stability after disruption | Briefly suppress a winner or show part of the second input in separate tests. Restore the cue. Compare with an undisturbed copy at the same elapsed time, then repeat with feedback disabled. | Does a small disturbance fade? Can a stronger one switch the pattern? Does feedback help beyond what the restored cue can do alone? |
| Self-organization | Repeat the probes with the initial untrained network and the trained one at the same activity budget. | Does learning make repeated views of one input more alike while keeping distinct inputs apart? |

For each trial record **who was active**, **who influenced the prediction**, and **whether the prediction was
right**. Measure overlap as the number of shared winners divided by the number in their union. Compare it with
a shuffled baseline that preserves how often each unit wins. Also test whether the input can be identified from
the pattern when individual winners change. A static pattern that wins for every input is a failure.

### Does the sender earn its recovery?

Keep a no-refund control. Compare three ways of allocating the same total refund among active senders.

1. **Timing.** A fired just before B.
2. **Influence.** In a matched copy with A's outgoing contribution withheld, B responded less.
3. **Chance.** Shuffle which active senders receive the refunds.

In the same paired forecasts, check whether withholding A worsens the prediction of the real outcome.
Making B fire and helping B predict correctly are separate achievements. If timing and influence differ, a shared
input may be giving A credit for B's response. If all three refund rules help equally, extra recovery may matter
more than who earned it. Track whether useful contributors crowd out the rested alternatives.

For continual learning, the final check is whether the old task still works **before any refresher** after
training on a new task. Record new-task acquisition too. A stable ensemble that never learns the second task
would solve only half the problem.

[Brain mechanisms](BRAIN.md) · [Research priorities](TOOLBOX.md#research-priorities)

[columns]: https://pubmed.ncbi.nlm.nih.gov/15937015/
[gan]: https://papers.nips.cc/paper/2014/hash/f033ed80deb0234979a61f95710dbe25-Abstract.html
[sparse]: https://pubmed.ncbi.nlm.nih.gov/29697371/
[competition]: https://pubmed.ncbi.nlm.nih.gov/30842660/
[development]: https://www.nature.com/articles/s41593-018-0247-5
[recall]: https://pubmed.ncbi.nlm.nih.gov/27516599/
[intrinsic]: https://pmc.ncbi.nlm.nih.gov/articles/PMC6772630/
[depression]: https://pubmed.ncbi.nlm.nih.gov/11988174/
[rivalry]: https://pubmed.ncbi.nlm.nih.gov/20045887/
[drift]: https://www.nature.com/articles/s41467-021-25436-3
[atp]: https://pubmed.ncbi.nlm.nih.gov/24529383/
[glutamate]: https://pubmed.ncbi.nlm.nih.gov/24559677/
[retrograde]: https://pubmed.ncbi.nlm.nih.gov/12910242/
[calyx]: https://pubmed.ncbi.nlm.nih.gov/22578503/
[stdp]: https://pubmed.ncbi.nlm.nih.gov/22920249/
[timing]: https://elifesciences.org/articles/29688
[cultures]: https://pubmed.ncbi.nlm.nih.gov/36035995/
[young]: https://pubmed.ncbi.nlm.nih.gov/29849154/
[barnes]: https://pubmed.ncbi.nlm.nih.gov/26050045/
[zhao]: https://elifesciences.org/articles/83813
[pruning]: https://pubmed.ncbi.nlm.nih.gov/12490942/
[homeostasis]: https://pmc.ncbi.nlm.nih.gov/articles/PMC7864886/
[injury]: https://journals.physiology.org/doi/full/10.1152/physrev.00011.2017
