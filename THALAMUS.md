# Thalamus, correlated activity and cortical feedback

**Working hypothesis 2 · 2026-12-26** · [Brain map](BRAIN.md#routing-and-attention) · [Toolbox](TOOLBOX.md#sorting-signals) · [Cortical columns](CORTICAL_COLUMNS.md)

**If two inputs repeatedly fire together, could they gradually come to reach the same group of cortical
neurons?** Imagine a bundle of wires from an eye. We can follow each wire over time, but nobody tells us
which part of the image it represents. As the eye moves, nearby wires often change together. A circuit
could use those coincidences to learn which wires to read together.

The most interesting step in [Baraban’s *Artificial General Intelligence Concept*][article] is to put the
cortex’s own outputs back in the bundle. Once a group learns to detect a moving edge, **the edge detector
becomes a new sensor**. The same process could discover which other signals tend to accompany it.

## The proposed loop

```text
current sensory activity ───┐
                            ├──► learned neighborhoods ──► local cortical competition
previous cortical activity ─┘                                        │
             ▲                                                       │
             └────────────── features returned on the next pass ◄────┘
```

In this model a wire keeps its identity across observations. It needs no label saying “vision”, “sound”
or “cortical output”. Sorting changes **who receives related signals together**. It can happen by changing
connection strengths while every cell stays in place.

There are two timescales. On a single pass, the current inputs and recent activity determine which groups
respond. Over many passes, repeated relationships change which inputs reach each group. The article proposes
that successive groups could discover more complex features, and that connections between cortical groups
could stabilize familiar patterns and prepare likely successors as the map changes. Those are separate
predictions. A system can learn neighborhoods and still fail to predict what comes next.

An extension of this hypothesis is that returning activity could also serve as a cue. A cue could
[change which signals get through](#attention-by-similarity) while the learned neighborhoods stay fixed.

## What counts as firing together?

| Relationship | Example from the cursor game | What the sorter could learn |
|---|---|---|
| Simultaneous activity | Several pixels brighten together whenever one command square lights up. | Which pixels describe one signal. Count coincidences above what their individual firing rates would predict. |
| Opposite activity | An edge moves back and forth between two positions. One detector goes quiet as another activates. | A shared boundary. Absolute correlation can put the two close together even if they never fire together. |
| Ordered activity | A command lights up, then the cursor moves one tick later. | Which event tends to follow another. Compare the two time directions and keep the direction of the link. |
| Shared context | Two competing columns take turns responding to the same command. | Which columns have similar partners even though they seldom overlap. |

There is a simple check on the distinction between coincidence and sequence. Shuffle the timestamps of
**all channels together** in one fixed window. Same-time Pearson correlations and mean squared differences
stay exactly the same. A consistent one-tick lead can disappear. Shuffling **each channel independently**
also breaks their alignment. These statements concern the scores on a fixed window. An online learner
can still be sensitive to the order in which it sees different windows.

## What biology supports

The dorsal lateral geniculate nucleus (dLGN) is a visual relay in the thalamus. We can ask what shapes
its retinal inputs, what its cells do with those inputs and how cortex affects both processes.

| Question | Finding | Limit |
|---|---|---|
| Can timing change the map? | In young mice, synchronizing activity across the two eyes increased the overlap of their projections in the dLGN. In another mouse study, removing molecular guidance cues changed where the eye-specific territories formed even when the two eyes' inputs segregated. [Zhang et al., Fig. 7][timing] · [Pfeiffenberger et al.][guidance] | These studies concern developing retinal inputs **to** thalamus. Reassignment of thalamic outputs to cortex in adults is a further claim. |
| How might a local connection learn this? | In slices of developing rat visual thalamus, a burst in a retinal input overlapping a burst in the receiving cell strengthened the connection. Separated bursts weakened it slightly. [Butts et al.][bursts] | Each input could compare its activity with the receiving cell. This could avoid comparing every pair of wires. Here timing mattered on the scale of roughly a second between bursts. |
| Are functionally similar inputs near one another? | In awake mice, endings of different retinal axons within a few micrometers of each other often preferred similar motion directions or brightness changes. Some contacted the same branch of a receiving neuron. [Liang et al.][fine] | This is evidence for local grouping. The layout alone cannot tell us how it formed. |
| Can cortex help shape the incoming map? | Disrupting cortical activity during a developmental window in mice increased the number of retinal inputs driving each visual relay neuron. [Thompson et al.][refinement] | Feedback can influence which inputs persist. How the cortex selects them remains open. |
| Can a cell combine cortical and sensory events now? | In anesthetized mice, some cells in the somatosensory thalamus responded more strongly to appropriately timed whisker and cortical inputs than the sum of the two responses alone. [Groh et al., Fig. 6][converge] | This demonstrates sensitivity to relative timing in existing connections. We would need a lasting change to infer learned sorting. |

There is also a reverse possibility. In cats, feedback from visual cortex made the coincident firing of pairs
of thalamic cells more selective for the orientation of a moving pattern. **The loop can help create the
correlation we propose it learns from.** [Andolina et al.][precision]

The evidence supports local interactions between timing, wiring and feedback. The article's stronger
proposal of a single rule treating all sources alike remains open. Anatomical pathways constrain the
available partners. For example, some layer 5 cortical signals drive higher-order relays, while layer 6
feedback can adjust how relay cells respond. [Review of thalamic pathways][pathways] · [Routing and attention](BRAIN.md#routing-and-attention)

## What our sorter actually learned

Our software used histories of pixel intensities and model outputs. We can inspect the neighbors of each
channel in the [learned embedding](thalamus-sorter/SORTER.md) and trace which inputs reach each predictor.
The plotted two-dimensional map is one view of this information.

- **Sensory neighborhoods.** On an 80 × 80 moving crop, [S10] compared 1,000-tick histories by mean
  squared difference. At 50,000 ticks, 97.1% of links to the ten nearest neighbors were within five
  pixels on the original grid. These were continuous brightness signals. On color images [S14] also
  found that similar colors could bring distant positions together.
- **A common sorter can produce separate groups.** [S21] returned column outputs one tick later. Run 008
  found no mixed clusters. [S28] trained each local predictor to forecast its inputs two ticks ahead
  and returned four learned numbers per group. In the main run, no feedback code had a pixel among
  its ten nearest neighbors. Yet the next level of predictors read those codes exclusively. The loop
  built two substantial levels of predictors. It missed the planned criterion for a third.
- **The sign changes the answer.** [S28] normally accepted correlations above 0.5 in magnitude.
  We can classify a code by whether its value rises or falls with the pixel it tracks most closely.
  Across the eight nearest neighbors of each code, 50% of links joined codes of the same sign. With
  positive correlations alone that rose to 75%. The positive-only version is closer to the co-firing idea.
- **A better signal can still lead to worse behavior.** In [S22], comparing changes one tick apart
  raised the reported correlation with vertical position from 0.14 to 0.91, while sparse food collections
  fell from 98 to 61. And in [S23], even with the answer hidden during evaluation, random features
  reached 0.67 correlation on XOR versus 0.64 after training. A detector can look useful before it learns.

## When columns take turns

Suppose the [competition and recovery mechanism](CORTICAL_COLUMNS.md) works exactly as proposed.
The same cue evokes A, B and C. On the next presentation a rested D replaces C.

```text
cue                 first      second     third      fourth
active columns      A B C      A B D      A B C      A B D
```

C and D never fire together. Yet both appear with A and B. To distinguish substitutes from unrelated
columns, compare the partners each one tends to have **across many different cues**. If A and B fire
for every cue, they tell us little. If the same rare partners predict both C and D, a reader could learn
to recognize the group through either member. Check whether substituting D for C preserves the prediction
before treating them as interchangeable.

This suggests a choice about **what a column sends back**. In software we can record both its response to
the input before inhibition and its output after competition. The first could reveal that C and D recognize
the same cue. The second tells us which one won. Feed each version to a separate copy of the sorter while
keeping the competition and input sequence identical. Test whether a reader trained when C usually won
still recognizes the cue on trials where D wins. Check that different cues remain distinguishable too.

## Attention by similarity

**Could the cortex send back an example of what to look for?** Imagine watching several discs after
seeing one move up and to the right. The previous motion could make similar motion easier to pick out
anywhere in the next scene. A change of cue could redirect attention in a single pass.

Correlation is itself a measure of similarity. The distinction here is **what gets compared and when**.

| Operation | What we compare | What changes |
|---|---|---|
| Learn the map | Two channels' activity histories across many observations | Which signals reach the same group |
| Recognize substitutes | The sets of partners that usually accompany C and D | Whether a reader can recognize the cue with either winner |
| Direct attention | A pattern returned by cortex and each candidate pattern available now | How strongly each candidate influences the next prediction |

In the example above, C and D can both match the cue. Local competition and fatigue can decide which
responds this time. The cue can therefore favor a familiar pattern without having to name its next winner.

Each group could compare the cue with just the inputs that reach it. The [local learning note](LOCAL_LEARNING.md#how-far-can-attention-reach)
separates the range of this comparison from the range of the signals that teach it.

### Evidence for a feature match

In a [human imaging study by Lin et al.][color], people attended to red or green dots on one side of
the visual field. In part of the visual thalamus (the parvocellular subdivision of the LGN), the fMRI
response to dots on the **unattended side** was stronger when their color matched the attended color.
On the attended side the response decreased in the matching condition.
The study compared two colors and leaves open where the comparison happened.

**Remembering a cue and using it can come apart.** In a [human lesion study][memory], two people with
damage involving the ventrolateral thalamus recognized every cue in a repeat test. They were nevertheless
slower to find the target when the cue correctly guided search than on neutral trials. This small sample
suggests a useful control for our work on forgetting. If routing fails, check whether the model can still
report the cue and whether the old predictor still succeeds when selected directly.

For a graded effect, [Martínez-Trujillo and Treue][motion] recorded individual neurons in macaque
**visual cortex**. Attention changed their responses according to how closely the attended direction
of motion matched each neuron's preferred direction. Whether thalamic circuitry computes a similar
graded match or receives one through feedback is an open question.

### A test with the same scene and two cues

We already combined correlation and similarity in [vm-00289][V289]. We summarized which visual channels
varied together one clip apart, then compared that summary with three stored patterns by cosine similarity.
After 24 calibration examples, this reproduced 2,809 of 2,816 decisions from running all three predictors.
It selected a predictor for the whole scene. Here we want the same predictor to attend to different
parts of one scene.

**Proposed test, unrun.** Show a short example of motion, then two discs traveling in different directions.
Ask for the next position of the disc whose motion most closely matches the example.

1. Freeze the model and map. Present the identical two-disc clip twice, changing only the preceding
   example. Let the cue affect only the strength of each incoming signal. Give the predictor no other
   access to the cue. Randomize positions so a direction cannot identify a fixed location.
2. Test new directions and vary the angular difference. Record which disc received more weight and
   whether the prediction followed it. Compare with equal weights and shuffled cues.
3. Swap the two attention weights just before prediction. If the forecast follows the swap, the weights
   affect behavior. If only the displayed weights change, the predictor has found another solution.

The strongest result would be an immediate switch on the **first** presentation of a new cue, with the
preference weakening as the two motions become equally good matches. That would distinguish reuse of
a learned similarity rule from memorizing a few cue-to-location assignments.

### Does the cue have to look like a picture?

A cue might help us pick out an apple in a bowl even when we cannot voluntarily picture the apple.
The [imagery and inner speech hypothesis](IMAGERY.md) asks what information one system can send another,
and how to tell whether the receiving system uses it for selection, completion or rehearsal.

## Swap the partners

**Proposed software test, unrun.** Can we change a learned neighborhood by changing timing alone?

1. Among many other channels, give A and B the same sparse event train, and C and D a different one.
   Use equal event counts and independently chosen times for the two trains. Include other pairs that
   stay together throughout. Give the sorter no coordinates or pair labels.
2. Save the learned state and branch it. Keep the old pairs in one copy. In the other, swap B's and C's
   incoming trains so the pairs become A–C and B–D. Both copies see the same number of events for each
   channel and the same total activity at every tick. Use fresh event times for this phase.
3. Freeze learning after each phase. Measure the ranks of old and new partners in the embedding. Clear
   recent activity, stimulate one wire at a time and compare which downstream groups respond. Track how
   much untouched pairs drift. A durable change in the sorter should be visible even when the partner is absent.
4. Move one partner one tick later, then reverse the order. Test whether a directed score distinguishes
   the two cases. A symmetric neighbor list alone cannot report who came first.

For the full loop, compare aligned feedback, feedback from an independent matched episode and no feedback.
In the mismatched case, take all feedback channels from the same episode so their internal correlations
survive. Score forecasts against **new external observations**. If the map follows the pair swap but aligned
feedback beats neither control, we have evidence for sorting and no demonstrated prediction benefit from
the return path.

For continual learning, [the two reversed cursor rules][V481] offer a harder check. The old adapter already
read designated context lights. Could a sorter discover which signals belong together from anonymous
channels, then let a frozen reader predict both outcomes for the same board and command? Score the older
rule on the first return, before another update. This separates retained knowledge from rapid relearning.

[article]: https://kintaroai.com/docs/natural-intelligence/
[timing]: https://pmc.ncbi.nlm.nih.gov/articles/PMC3267873/
[guidance]: https://pubmed.ncbi.nlm.nih.gov/16025107/
[bursts]: https://pubmed.ncbi.nlm.nih.gov/17341130/
[fine]: https://pubmed.ncbi.nlm.nih.gov/29856953/
[refinement]: https://pubmed.ncbi.nlm.nih.gov/27545712/
[converge]: https://pmc.ncbi.nlm.nih.gov/articles/PMC4224239/
[precision]: https://pubmed.ncbi.nlm.nih.gov/17237220/
[pathways]: https://pmc.ncbi.nlm.nih.gov/articles/PMC11358609/
[color]: https://pmc.ncbi.nlm.nih.gov/articles/PMC12528770/
[memory]: https://pmc.ncbi.nlm.nih.gov/articles/PMC4012133/
[motion]: https://pubmed.ncbi.nlm.nih.gov/15120065/
[S10]: thalamus-sorter/00010-image-saccades/README.md
[S14]: thalamus-sorter/00014-knn-convergence/README.md
[S21]: thalamus-sorter/00021-closing-the-loop/README.md
[S22]: thalamus-sorter/00022-lateral-connections/README.md
[S23]: thalamus-sorter/00023-hierarchy/README.md
[S28]: thalamus-sorter/00028-codes-on-the-plane/README.md
[V289]: visual-motor-agent/00289-keys/README.md
[V481]: visual-motor-agent/00481-second-rule/README.md
