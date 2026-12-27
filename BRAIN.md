# Brain mechanisms and the research toolbox

**What should influence the next prediction? What should change after the result arrives? What should survive a
long absence?** These questions lead to different circuits and different experiments.

Consider a familiar maze with reversed controls. The wall is still a wall. The meaning of Left has changed.
An agent can notice the new cue, retrieve a different rule, learn a new mapping, or overwrite its movement model.
Those choices can all produce the right next move. Only some preserve the old game.

| Start with a question | Where to look |
|---|---|
| Which parts interact during a single move? | [A circuit map](#a-circuit-map) |
| Does the thalamus sort signals? Where does attention happen? | [Routing and attention](#routing-and-attention) |
| Can one active group prepare the next? | [Cortex and sequence](#cortex-and-sequence) |
| How can an expectation change what we see or hear? Can we think through a change without picturing it? | [Imagery and inner speech](IMAGERY.md) |
| Can each connection decide how to change using only signals that reach it? | [Local learning](LOCAL_LEARNING.md) |
| What holds a thought, a specific episode, a fact or a skill? | [Memory systems](#memory-systems) |
| How can a useful change become durable without destabilizing everything else? | [Plasticity and consolidation](#plasticity-and-consolidation) |
| Who chooses a move, predicts its effect and corrects it? | [Action and prediction](#action-and-prediction) |
| What might correspond to changing a model's hyperparameters? | [Chemical control](#chemical-control) |
| What does dopamine teach, and which earlier moves get credit? | [Dopamine and delayed credit](#dopamine-and-delayed-credit) |
| What have we built and what is still an analogy? | [A worked example](#a-worked-example) · [Open questions](#open-questions) |

**How to read this map.** The scope is human learning and behavior, with animal studies identified where they
supply circuit detail. It covers the systems most relevant to prediction, memory and action. A region can
participate in several operations. The same operation can depend on many regions.

The biology columns link to studies and reviews. The engineering columns describe analogies or proposed tests.
Numbered links point to our own reports in [sorting](thalamus-sorter/README.md) (S),
[LLM fundamentals](llm-fundamentals/README.md) (F) and [visual motor](visual-motor-agent/README.md) (V).
A successful software experiment establishes what that implementation did. The biological explanation needs
independent evidence. See the [research toolbox](TOOLBOX.md) for the methods and controls.

## A circuit map

Follow a single attempt to move around a wall. The arrows below show selected influences. Several paths run
at once, and the returning observation can contradict the prediction.

```text
Outside world → retina → visual thalamus ⇄ visual cortex ⇄ association cortex
      ↑                                         ⇅                 ⇅
      │                             attention and goals     event and place memory
      │                                         ⇅                 ⇅
      │                               frontal and parietal circuits
      │                                         ⇅
      │                      action selection via basal ganglia and thalamus
      │                                         ⇅
      └─ body ← spinal cord and brainstem ← motor cortex
                       ⇅                         ⇅
             sensory feedback → cerebellar loops via thalamus

Body state → brainstem, hypothalamus and insula → priorities and physiological responses
Outcomes and context → modulatory systems → changes in responsiveness and learning
```

This is a functional sketch. For example, the hippocampus and neocortex exchange information through medial
temporal regions, and an arrow can stand for several synapses. The diagram omits many direct connections,
including cortical routes to motor areas. [Anatomy overview][anatomy] · [Motor pathways][motor] ·
[Thalamic pathways][relay] · [Interoceptive circuits][interoception]

| During the move | Main contributors | What we can ask of an agent |
|---|---|---|
| Detect edges and changes | Retinal circuits already encode spatial contrast. In humans, neighboring visual field locations map systematically onto early visual cortex. [Retina][retina] · [Human visual maps][retinotopy] | Does the small cursor survive encoding, even when a wall touches it? [Vision checks](TOOLBOX.md#temporal-alignment-tests) |
| Identify the target and its relation to the body | Occipital visual areas interact with temporal and parietal streams. Object identity, spatial layout and visually guided action overlap across these pathways. [Visual streams][streams] | What changes when the cursor stays centered and every move shifts the scene? [V36] |
| Give the goal priority | Frontal and parietal areas bias selection. Superior colliculus circuits help orient eyes and head. A sudden task-relevant event can redirect selection. [Human attention][frontoparietal] · [Orienting][colliculus] | Does the agent follow the target across a boundary or keep selecting a fixed patch? [V208] |
| Recall the setting | The hippocampal system relates places and events. Prefrontal systems help use the current rule. [Human temporal context][temporal] · [Working memory][working] | Can identical final observations lead to different predictions after different histories? [V152] [V266] |
| Choose and execute | Cortical, basal ganglia and cerebellar loops interact with motor pathways in the brainstem and spinal cord. [Movement systems][movement] | Can the agent predict a blocked move and still make a different choice? [V453] |
| Evaluate and adjust | Sensory prediction errors can drive movement adaptation. Reward prediction errors can reinforce actions or cues. [Human reaching][reaching] · [Reward timing in monkeys][rpe] | Did the cursor move as expected? Was the outcome better or worse than expected? Track both. |

## Routing and attention

**Working hypothesis 2** · [Thalamus, correlated activity and cortical feedback](THALAMUS.md).
Could repeated co-firing teach a circuit which inputs belong together? The note traces the proposed loop
from sensory input to cortical responses and back, including what happens when the responding columns take turns.

**The thalamus is the closer match for regulating transmission. The hippocampus is the closer match for retrieving
a context that tells us what matters.** Both interact with cortical attention networks. Consider looking for a key
in a familiar room. Memory can suggest the usual shelf. Attention can prioritize that shelf. Seeing the key on
the floor should still change the search. Human experiments find that both remembered context and learned value
can guide visual attention. [Memory-guided attention][guided] · [Attention and encoding][attend]

### Three meanings of sorting

| Operation | Biological evidence | Corresponding tool and its limit |
|---|---|---|
| **Organize a map** over development or experience | Molecular guidance and patterned neural activity both shape visual projections in developing animals. A spatial map can preserve nearby relationships before an adult sees a particular scene. [Map development][maps] | [Moving crops](TOOLBOX.md#moving-crops-and-a-rolling-signal-buffer) recovered local neighborhoods from correlations [S10]. Similar colors at distant locations can also group together [S14]. |
| **Select a signal** for the current task | Attending to a sound can reduce the influence of a competing visual cue. A mouse experiment traced part of this effect through prefrontal control of an inhibitory thalamic circuit. [Wimmer et al.][trn] | Choose a stream or adjust its gain, meaning how strongly a given input affects downstream activity. Evaluate on conflicting cues with the weights frozen. |
| **Choose where to learn** after feedback | Local synaptic activity and later chemical signals can interact in specific circuits. The evidence for attention alone cannot tell us which synapses will change. [Mouse striatal synapses][eligibility] | [Separate the prediction threshold from the training threshold](TOOLBOX.md#separate-thresholds-for-forecasting-and-training). Refusing updates protected the old letter skill but left the paddle almost unlearned [V320]. |

### The thalamus contains several different circuits

| Circuit | Evidence | Analogy for our system |
|---|---|---|
| Lateral and medial geniculate nuclei, ventral posterior nuclei | Major routes to cortex for vision, hearing and body sensation, respectively. Smell reaches primary olfactory cortex without this first thalamic relay. [Vision][relay] · [Hearing][hearing] · [Body sensation][somatic] · [Smell][smell] | Preserve the identity and timing of each stream before combining them. A missing input and a measured zero carry different information. |
| Thalamic reticular nucleus (TRN) | An inhibitory population around much of the thalamus can regulate relay cells. Perturbing its visual sector altered selection between light and sound in mice. [Wimmer et al.][trn] | Test whether suppressing a competing stream helps detection and what useful evidence is lost. |
| Pulvinar | In macaques, attention tracked coordination between the pulvinar and visual areas. Inactivation impaired attention and weakened sensory responses. The intervention affected both. [Recordings][pulvinar] · [Inactivation][pulvinar-causal] | Test whether two processors exchange information at the right time. We varied the age of the selector's feedback with fixed forecasts [V390]. |
| Mediodorsal thalamus and prefrontal cortex | In a mouse task, thalamic activity helped sustain rule-dependent patterns in prefrontal cortex. [Schmitt et al.][md] | Keep a task context active across ambiguous observations. Reset it or swap it between histories to test its effect [V266]. |
| Higher-order relays between cortical areas | In studied mammalian circuits, cortical output can reach another area directly and via thalamus. Some relay cells receive converging cortical inputs. [Circuit review][relay] · [Mouse anatomy][convergence] | Compare a direct pathway, one with an intermediate relay and both together at equal compute. [V189] tested multiple predictions separately. |

**Could similarity direct attention?** In a [human color attention study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12528770/),
part of the visual thalamus responded more strongly to an ignored stimulus when it matched the color people
were attending to elsewhere. The [two-disc proposal](THALAMUS.md#attention-by-similarity) asks whether a
returning cortical pattern can favor similar motion in a new scene while the map stays fixed.

**Where the sorter hypothesis stands.** There is evidence for topographic organization, convergent input,
contextual gating and feedback. A general-purpose thalamic similarity sorter that continually reorganizes all
modalities, or one complete world state held in the thalamus, remains speculative.

## Cortex and sequence

**Working hypothesis 1** · [Cortical columns, competition and recovery](CORTICAL_COLUMNS.md).
Can neighboring groups take turns while preserving a recognizable pattern? The note examines whether downstream
activity can help a sender recover, when silence affects cell survival and which parts our earlier experiments tested.

The neocortex is the layered outer sheet covering most of the cerebral hemispheres. Sensory regions, association
regions and motor regions differ in circuitry and connectivity. The same scene can engage several at once.
[Human anatomy][anatomy] · [Variation among cortical circuits][cortex]

| Mechanism | What the evidence supports | What to try in software |
|---|---|---|
| Layers and feedback | In a common sensory arrangement, thalamic input strongly reaches layer 4. Superficial layers communicate across cortical areas. Some layer 5 cells drive higher-order relays. Layer 6 sends feedback that can change how thalamic relay cells respond. Details vary by area. [Sensory input][layer4] · [Cortical circuits][cortex] · [Thalamic review][relay] | Give a processor two outputs, a proposal about the scene and a signal that changes how much evidence to admit next. Disable each independently. |
| Columns and local competition | Macaque visual cortex can show similar orientation preferences across depth. Column organization varies across species and areas. In a separate mouse study, stimulating individual visual neurons preferentially suppressed similarly tuned neighbors. [Macaque recordings][column] · [Comparative review][columns] · [Mouse perturbation][competition] | Let redundant features compete locally while different features coexist. Compare soft competition, fixed winners and shuffled assignments [V206] [V211]. A 10% activation budget is our design choice. |
| Feedback and readiness | Feedback to mouse visual cortex can engage local branches of dendrites, the input structures of neurons. A response can depend on activity arriving from elsewhere. [Fişek et al.][dendrite] | Vary the surrounding scene while the center stays identical. Check whether feedback amplifies or suppresses a local response. |
| Sequence and timing | Human hippocampal activity distinguished sequences even when the same object appeared at the same position. Mouse visual responses can become sensitive to learned order and timing. [Human imaging][temporal] · [Mouse sequence learning][sequence] | Swap the first two cues, keep the ending identical, then vary the duration of each cue. Test order and elapsed time separately [V265] [V288]. |

**Could one active group prepare the next?** One hypothesis is that an earlier event lowers the evidence needed
to activate a likely successor. Direct access to the ordered cues already solved one test, with no measurable
benefit from extra predictive feedback [V265]. With 24–64 distractor frames, a recurrent model answered both cue
orders correctly at **8,191 of 8,192 paired grid positions**. Resetting it left identical endings, making a joint
success impossible. Swapping the final states between histories reversed the answers [V266].

The swap shows that earlier information influenced the answer through the stored state. Recurrent activity,
temporary changes at synapses and sequences of primed populations are possible biological mechanisms.

Predictive coding is one family of theories about what cortical feedback carries. Feedback anatomy alone cannot
identify a particular learning objective, loss function or number of refinement passes. [Evidence review][pc] ·
[Our refinement tests](TOOLBOX.md#iterative-refinement) · [Local competition note](visual-motor-agent/notes/cortical-routing.md) ·
[Ordered context note](visual-motor-agent/notes/ordered-context.md)

**Working hypothesis 3** · [Perception, imagery and inner speech](IMAGERY.md).
Could a prediction from one system become the next input to another? The rotating apple illustrates
why we should measure spatial reasoning, sensory reconstruction and the experience of imagery separately.

**Working hypotheses 5 and 6** · [Communication between Transformers](COMMUNICATION.md).
One proposal gives text, speech and hearing to different learners. The other asks what two learners
can say to one another when they share a few symbols and have to discover their meanings.

### When connections mature

The proposal is to give young branches many candidate connections, strengthen useful paths and
slow down changes as each branch gains experience. Human development offers a useful distinction
between changing **connections** and changing the **number of neurons**.

- In human tissue, synaptic density peaked earlier in auditory cortex than in the prefrontal region
  studied. Net synapse elimination also continued longer in the prefrontal sample.
  [Huttenlocher and Dabholkar][synaptiming]
- A separate study found substantial remodeling of dendritic spines on human prefrontal neurons
  continuing into the third decade of life. Spines are small structures that host many excitatory
  connections. [Petanjek et al.][spinedev]
- In ten children from birth to age three, researchers found no detectable change with age in the
  total number of neocortical neurons. A stable total can hide changes in individual cells. The
  evidence here gives little support to widespread elimination of surplus neocortical neurons in
  the first few years as the main explanation for maturation. [Kjær et al.][neurondev]

These measurements leave open how a column acquires its selectivity. They do not establish that
pruning creates columns or prevents catastrophic forgetting. The [branching model](BRANCHING.md#what-a-branch-needs)
lets us test changes to connectivity, temporary activation and resistance to further learning independently.

[Back to the questions](#brain-mechanisms-and-the-research-toolbox)

## Memory systems

There is **no universal 15-minute handoff** from short-term to long-term memory. A person may hold a few items
through a short delay and still struggle to form a lasting memory. An interruption, a larger load or a need to
bind multiple details can change which systems a task recruits even at a short delay.
[Human lesion and imaging review][shortlong] · [Multiple memory systems][systems]

| What is remembered? | Likely contributors and evidence | How to tell the capabilities apart in a model |
|---|---|---|
| **Working memory** — which rule is active now? | Sensory, prefrontal and parietal populations can carry task information during a delay. Persistent firing is one mechanism. Temporary changes in connectivity are another proposal. [Distributed activity][working] · [Activity-silent hypothesis][silent] | Freeze base weights, insert distractors and reset only transient state. Compare a longer context, recurrent state and decaying changes to weights [V94] [V152] [V266]. |
| **Episodic memory** — what happened here, and in what order? | The hippocampus and neighboring medial temporal regions bind details to their context. Connections through the fornix, mammillary bodies and anterior thalamus also matter for recollection. [Memory systems][systems] · [Extended circuit][axis] | Retrieve a particular recent event using a partial cue. Give the same image two different predecessors and check whether the retrieved outcome follows the right episode. |
| **Space and time** — where am I on this route? | Recordings in humans undergoing clinical monitoring revealed grid-like firing during virtual navigation and cells sensitive to time during a memory task. The latter predicted how strongly recall clustered in time. [Spatial firing][grid] · [Time cells][timecells] | Track place, order and elapsed time separately. [V288] varied the timing of letters. Try changing speed on a fixed route. A location code alone gives no guarantee of a good detour [V472]. |
| **Semantic memory** — what is generally true? | Facts and concepts can be used outside the episode in which they were learned. Medial temporal and distributed cortical systems contribute to learning and reorganizing that knowledge. [Memory systems][systems] · [Consolidation][consolidation] | Ask for the same fact in a new wording or direction. In our fact experiments, rapid acquisition could coexist with poor transfer [F20] [F21]. |
| **Procedural learning** — what do I do next? | Learning a skill or habit can survive impairments in conscious recollection. Contributions from striatal, cortical and cerebellar circuits depend on the task. [Memory systems][systems] · [Striatal learning][striatum] | Compare a repeated route with a changed goal or obstacle. A practiced sequence can succeed until the required action changes [V433]. |
| **Priority for later memory** — which events deserve extra weight? | The amygdala can influence consolidation. In a small human intracranial study, brief stimulation after selected neutral images improved next-day recognition without reported emotion. [Inman et al.][amygdala] | Vary which examples are retained while holding the number constant. [V25] compared surprise, recency and random storage. Task value could be another criterion. |

### Separating similar episodes and completing partial ones

Remembering last night's parking spot instead of today's is a useful example of interference. **Pattern separation**
makes similar episodes easier to distinguish. **Pattern completion** lets a partial cue recover the rest of the
right episode. Increasing one capability can harm the other in a model.

[Computational accounts][ca3] emphasize sparse coding in dentate gyrus and recurrent connections in hippocampal area CA3.
Human imaging supports separation-like responses in dentate gyrus and reinstatement of associated details during
recall. These experiments leave room for multiple mechanisms and interactions across subfields.
[Similar-item imaging][separation] · [Cued recollection][completion]

Our closest tools address different halves of the problem. [Sparse signatures](TOOLBOX.md#sparse-visual-signatures)
distinguish inputs. [Visual lookup](TOOLBOX.md#visual-lookup-by-temporal-correlations) retrieves a recipient for a
partial history. A decisive check would vary cue corruption and the similarity of competing episodes independently.
Count correct retrievals, wrong confident matches and refusals. A system can reduce false memories simply by
refusing every query.

## Plasticity and consolidation

**Working hypothesis 4** · [Local learning, competition and reward](LOCAL_LEARNING.md).
An error can be detected in one circuit and affect many local decisions. The note separates the reach
of attention, the resources available for learning and the signals that tell a connection when to change.

**A change in behavior can come from a temporary state, a changed connection, or a different memory being
retrieved.** First freeze learning and reset one candidate state at a time. Next test retention before the first
return update. Finally compare the rate of relearning [V409].

| Process | What changes | Closest model comparison |
|---|---|---|
| Short-term synaptic plasticity | Recent activity can temporarily facilitate or depress transmission at a synapse. Duration and sign vary by connection. [Presynaptic review][shortplastic] | Compare a temporary gain change, recurrent state and [decaying fast weights](TOOLBOX.md#decaying-fast-weights-as-short-memory) with the base model frozen. |
| Long-term potentiation and depression | Activity can strengthen or weaken synaptic transmission beyond the inducing event. The induction conditions depend on the synapse and circuit. [Plasticity review][ltp] | Compare durable local changes with a full-model update. Selectivity alone does not ensure retention [V403]. |
| Metaplasticity | Prior activity changes the conditions under which future strengthening or weakening occurs. [Abraham][meta] | Let a history of reliable predictions alter the threshold for accepting an update. Match the total number of updates against random skips. |
| Divisive normalization | A response can be scaled by the pooled activity of a group. This regulates current responses. [Normalization review][norm] | Measure activation magnitude and rank separately. A shared positive divisor preserves rank, so an explicit winner budget does additional work. |
| Homeostatic plasticity | Cells can compensate for sustained changes in activity, sometimes scaling many excitatory inputs together. This can preserve relative strengths. [Synaptic scaling review][scaling] | Compare a slow utilization target against a penalty for just having won. Track inactive experts, turnover and retained skills [S27] [V202]. |
| Structural support | White matter carries signals over distance. The corpus callosum connects the hemispheres. Glia support synapses and myelination, and some participate in circuit remodeling. [Callosal anatomy][callosum] · [Glial review][glia] | Track communication cost, delay and connectivity separately from model size. We have no direct equivalent of these cell types. |

### From an experience to a durable memory

**Synaptic consolidation** concerns stabilization of changes within cells and connections. **Systems consolidation**
concerns changes in how networks support later recall. Hippocampal and cortical regions can both contribute at
encoding. How much richly detailed remote recollection continues to require the hippocampus remains debated.
[Consolidation review][consolidation]

| Mechanism | What has been seen | Closest tool here |
|---|---|---|
| Reactivation during rest | Rodent hippocampal ensembles can express compressed sequences during awake pauses. Disrupting ripple-associated activity during rest impaired spatial learning in rats. This intervention changed more than the contents of a specific sequence. [Awake replay][awake] · [Disruption experiment][disrupt] | [Replay stored episodes](TOOLBOX.md#spaced-replay-of-stored-episodes), preserving their order. Shuffle within an episode as a control. |
| Coordination during sleep | Human recordings show coordinated timing of slow oscillations, sleep spindles and hippocampal ripples during non-REM sleep. Reactivation of late encoding patterns around ripples predicted later memory. [Human sleep timing][sleep] · [Item reactivation][reactivate] | Compare identical offline updates clustered into rest periods versus interleaved with observation. Keep total updates and available data equal. |
| Imagining alternatives | Human studies associate the default network, including medial prefrontal and posterior midline regions, with remembering and imagining possible events. These observations leave the learning rule open. [Default network review][default] | Use a frozen predictor to construct alternatives, then check feasibility, novelty and the effect on later choices [V263] [V471]. |

These findings support selective reactivation as a research direction. They leave the storage format open.
Our **replay** uses recorded examples. Our **dreams** generate predicted states without fresh observations.
A **moving teacher** averages parameters and constrains the student on current examples. The last approach can
work without either mechanism [V432]. None of these results establishes that human dream experience supplies
training targets.

### How slowly do people forget?

Human retention spans very different timescales. A [single-person study of relearning lists][savingsstudy]
measured savings after intervals from 20 minutes to 31 days. In [Bahrick's study of school Spanish][bahrick],
retention declined over the first three to six years, then showed a long plateau. Some material was
accessible after 50 years. Initial training and whether people had to recall or recognize an answer mattered.

For our [student and two teachers](MASKED_PREDICTION.md#a-student-and-two-teachers), measure the shape
of the loss over a long absence. Can the student still act alone, can a teacher's cue recover the skill,
and does relearning take fewer examples? These tests distinguish several kinds of retained information.
The studies give us no conversion from human years to optimizer updates.

[Back to the questions](#brain-mechanisms-and-the-research-toolbox)

## Action and prediction

A useful distinction for the cursor world is between **predicting the outcome of a supplied command**, **choosing
which command to issue** and **judging the result**.

| System | Contribution and evidence | Software analogy or diagnostic |
|---|---|---|
| Orbitofrontal cortex | Human imaging found information about task states that had to be inferred from recent events. Other work links this region to expected outcomes and their value. [Hidden states][ofc] · [Value review][value] | [V481] used visible lamps. A hidden-state test would remove them and require the agent to infer the rule from recent outcomes. |
| Anterior cingulate and frontal control networks | Effort, conflict and outcomes affect these circuits. One influential theory proposes estimating whether additional control is worth its cost. [Control theory and competing accounts][acc] | Trigger extra search when the expected improvement justifies the computation. Compare with the same number of searches at random times. |
| Basal ganglia, including striatum | Loops through cortex, striatum, pallidal and nigral output nuclei and thalamus contribute to selecting and learning actions. Different circuits contribute to habitual and goal-directed behavior. [Basal ganglia review][bg] · [Skills and habits][striatum] | Compare a cached action with deliberate planning. Change the consequence of an action and test whether choices adapt before extensive retraining. |
| Premotor, supplementary motor and primary motor regions | Interacting cortical populations prepare and execute movements. Descending signals interact with brainstem and spinal circuits that also use sensory feedback. [Motor cortex][motorcortex] · [Descending pathways][motor] | Separate the desired action from its execution. Feed the actual result back, including failed movements [V452] [V453]. |
| Cerebellum | Human reaching experiments implicate the cerebellum in adaptation driven by differences between predicted and actual sensory consequences. A forward model is one account of part of this function. [Human adaptation][reaching] · [Forward model review][cerebellum] | Give the predictor an internal copy of the issued command. Compare the predicted next state with the measured one. Test alternative commands on identical boards [V473]. |

**Accurate forecasts can accompany poor choices.** An agent can learn perfectly that pushing against a wall
leaves it in place. Even a reward prediction error can be zero if the agent expects to fail. Our maze player
sometimes correctly anticipated repeated collisions [V453]. Another run ended with 9,067 consecutive Up choices.
At its final frozen test it predicted its own next board correctly 98.6% of the time and solved zero of 288 mazes
[V463].

[Back to the questions](#brain-mechanisms-and-the-research-toolbox)

## Chemical control

The closest analogy to **hyperparameter tuning** is a feedback loop that changes how a circuit responds or learns
as conditions change. Four possible effects matter for our agent. A signal could change which cue wins, which
action is chosen, which connections may change, or which event gets revisited later. Faster learning is only one
possibility.

**Neuromodulation describes an effect.** Chemical messengers can change the responsiveness, transmission or
plasticity of target circuits. **Endocrine signaling describes a route.** Endocrine cells release hormones
into the bloodstream to act on cells with the appropriate receptors. The same molecule can play different roles
depending on its source and destination. Here dopamine means signaling inside neural circuits.
[Cell signaling][chemical] · [Neuromodulation review][modulation] · [Primate prefrontal circuits][pfc]

**How can one chemical change a computation?** A receptor activates processes inside a cell. Those processes
can change which ion channels are open and how strongly the cell responds to its inputs. In a monkey working-memory
task, blocking a particular class of channels protected prefrontal activity from suppression by strong dopamine
D1 receptor stimulation. Hormone effects can also span several timescales. Glucocorticoid feedback includes rapid
effects and slower changes involving gene expression. [D1 and ion channels][channels] · [Hormonal feedback][hpa-feedback]

One way to translate this into code is to give each recipient its own bounded response to a shared signal.
Under uncertainty the router might test more candidates while the trainer becomes **more conservative** about
changing weights. Changing these independently tells us whether the benefit comes from finding an existing skill
or from acquiring one. [Specialist selection](TOOLBOX.md#specialist-selection) · [Allocating training](TOOLBOX.md#allocating-training)

### Signals that change processing and learning

| Signal and important sources | What the experiments show | Possible control in an agent | What else to measure |
|---|---|---|---|
| **Dopamine** from midbrain populations including the ventral tegmental area and substantia nigra | Some responses track reward prediction errors. Dopamine also contributes to motivation and movement. The effect depends on the circuit and timing. [Reward timing][rpe] · [Interpretations][berke] | Use a signed outcome error to reinforce recently eligible action choices. Keep a separate control for willingness to act. | Compare later choices with learning off. Faster action during a reward pulse can mimic improvement. |
| **Noradrenaline** (norepinephrine) from the locus coeruleus | In mice, signals before a response facilitated execution. A more widespread signal after adverse feedback increased sensitivity on the next trial. [Breton-Provencher et al.][lc] | Temporarily increase the number of hypotheses examined after a surprising failure. | Count false switches, compute and time to settle. Noise can also be surprising. |
| **Acetylcholine** from basal forebrain projections to cortex | Brief cholinergic stimulation in mice increased cue detection when timed with real cues. On trials without cues it increased false reports. [Gritton et al.][ach] | Raise the influence of a weak sensory cue relative to a prior expectation. | Measure false alarms as well as hits, then remove the gain change and retest. |
| **Serotonin** from raphe nuclei | In a mouse foraging task, changing serotonin-neuron activity affected adaptation as predicted by a model with uncertainty-dependent learning rates. The rate was inferred from choices. [Grossman et al.][serotonin] | Adapt the rate of updating a particular estimate when evidence suggests the world changed. | Contrast a rule switch with noisy outcomes from an unchanged rule. Compare with a fixed rate at equal update magnitude. |

These associations are examples drawn from particular tasks. Each system has several targets and receptor types.
A fixed dictionary such as “serotonin sets the learning rate” would discard that specificity.

### Body state and hormones

| Feedback system | Biological role | Design analogy |
|---|---|---|
| Brainstem, hypothalamus and insula | Internal sensory pathways convey signals about the body's condition. Hypothalamic and brainstem circuits help regulate autonomic and endocrine responses. Insular circuits contribute to representing internal state. [Interoception][interoception] · [Hypothalamus][hypothalamus] | Supply a body-state input alongside external observations. Change hunger with the scene held fixed and test whether priorities change while predicted physics stays stable. |
| Energy regulation | Leptin from fat tissue provides information about energy stores. Ghrelin from the stomach can promote feeding. Their effects interact with neural and other hormonal signals. [Energy regulation][energy] | Separate a slow energy reserve from immediate food cues. Check for saturation before using a clipped hunger signal as a target [V99]. |
| Hypothalamic–pituitary–adrenal axis | Hypothalamic signals stimulate pituitary release of ACTH. ACTH stimulates the adrenal cortex to release cortisol in humans. Glucocorticoids participate in feedback that limits the response. [Stress pathway][hpa] | Maintain a bounded state that rises with persistent difficulty and relaxes after recovery. Compare its effects on encoding, later consolidation and retrieval separately. |
| Circadian and arousal systems | The hypothalamic suprachiasmatic nucleus coordinates daily timing using light information. It indirectly controls pineal melatonin rhythms. Hypothalamic and brainstem circuits help maintain wakefulness. [Circadian timing][circadian] · [Arousal circuits][arousal] | Separate scheduling a period of offline processing from choosing the memories and updates within it. Test each independently. |

**Why timing matters.** Across 113 human studies, acute stress near retrieval generally impaired episodic memory.
Stress after encoding could improve later recall, especially when learning and stress occurred in the same setting.
The size of the cortisol rise did not reliably predict the size of the memory effect. In a separate rat experiment,
the memory benefit of corticosterone given after training depended on noradrenergic activity in the amygdala.
The human studies concern stress as a whole. The animal experiment helps isolate one chemical interaction.
[Human meta-analysis][stress] · [Rat experiment][glucocorticoid]

## Dopamine and delayed credit

### Attention, motivation and learning can come apart

- **Attention now.** In macaques, altering D1 receptor activity in a frontal eye field changed responses in
  visual area V4. In a human imaging study, previously rewarded distractors captured attention after rewards
  stopped. Individual differences correlated with an indirect measure of striatal dopamine release.
  Prior reward can attract attention to the wrong thing. [Macaque intervention][d1] · [Human PET study][pet]
- **Acting now.** An animal may initiate an action sooner or act more vigorously without learning a different
  action. Reward and motivation studies distinguish these effects from later changes in choice. [Berke][berke]
- **Learning for later.** In monkeys, some dopamine neurons responded more strongly to unexpected rewards and
  reduced firing when an expected reward failed to arrive. In rats, activating dopamine neurons at reward
  delivery could teach a cue that otherwise predicted no additional reward. [Recordings][rpe] · [Causal test][causal]
- **Dose and context.** In one primate working-memory task, a low dose of a D1 agonist sharpened prefrontal tuning.
  Stronger stimulation degraded it. A larger signal can therefore have the opposite effect in the same circuit.
  [D1 dose study][inverted]

### Which earlier action deserves credit?

Suppose the agent turns away from the target to go around a wall. Several moves later it clicks successfully.
A change applied only at the click may strengthen an action it already performs well. An **eligibility trace**
temporarily marks earlier activity so a later teaching signal can affect those earlier choices.

In one mouse striatal preparation, dopamine selectively strengthened connections active about two seconds earlier
among the delays tested. This demonstrates timing sensitivity in that preparation. It supplies no conversion
from seconds to our training ticks. [Synaptic experiment][eligibility] · [Three-factor learning rules][threefactor]

Here is one **engineering proposal** for an action policy. The policy assigns probabilities to commands. A
second estimator predicts the discounted sum of future rewards, called the value. A temporal-difference error
measures how much the observed reward and the new state change that estimate.

```text
reward error       = reward + discount × estimated next value − estimated current value
action trace       = decay × previous trace + gradient of log probability of chosen action
policy weight step = step size × reward error × action trace
```

Use zero next value at a terminal state and clear the trace between episodes. A positive error moves the
policy along the accumulated action gradients. A negative error reverses that step. With shared weights the
gradients can conflict. An expected click can give little additional learning. Recency is only a rough guide
to which actions actually helped.

This example requires an action distribution and a value estimate. Applying a negative multiplier to our entire
image-prediction loss would reward inaccurate predictions on bad outcomes. A blocked move should still train
the world model to predict the wall correctly, even when the policy learns to avoid the move.

### What the cursor experiments already tested

Each schedule used one seed. Live success is the fraction of resolved attempts ending in a hit over 100,000
decisions with exploration assistance. At the final checkpoint the 360-layout test disabled assistance and learning.

| Intervention | Live attempts ending in a hit | Unassisted obstacle wins | What changed |
|---|---:|---:|---|
| Constant rate [V424] | 65.6% | 114/360 | Reference |
| Raise rate around a hit [V424] | 35.0% | 60/360 | Changed four updates across the predictor |
| Match the raised rate's average [V425] | 31.7% | 35/360 | Used a constant rate 6.76% above the reference |
| Halve rate around a hit [V428] | 27.8% | 48/360 | Same timing, opposite direction |
| Credit earlier displacements [V425] | 72.4% | 123/360 | Added part of a decaying mean of previous prediction gradients at a successful click |

Raising the average rate alone also hurt, so timing cannot explain the whole result. The trace helped live
play. It gained six unassisted wins at 75k and nine at 100k, below the target of 18 at both checks.
It also credited reversals and used success as a trigger. It had no signed estimate of reward surprise.
The policy rule above therefore remains a distinct proposal. [Toolbox entry](TOOLBOX.md#reward-timing-and-eligibility-traces)

[Back to the questions](#brain-mechanisms-and-the-research-toolbox)

## A worked example

### The same board under two control rules

Suppose the cursor needs to move left. Under the usual controls it should press Left. Under horizontally
reversed controls it should press Right. Here is how the biological questions translate into decisions about
our architecture. The decomposition is a proposal. The linked experiments tested individual parts.

| Decision | What to keep separate | What we already know |
|---|---|---|
| **Observe** | Preserve the board and the pattern of command lights. | When two contexts had equal brightness, an adapter that had worked almost perfectly dropped to zero joint accuracy [V479]. Total light was a shortcut. |
| **Attend** | Highlight which lamps differ from the board's average. Keep the original pixels for the movement model. | Centering the five lamp readings restored 99.81% paired movement accuracy [V480]. This is a hand-designed input transformation. |
| **Retrieve** | Decide whether the rule comes from a visible cue, a remembered outcome, or an unresolved guess. | The cue was visible in [V481]. Our ordered-history tests show what earlier context can supply [V266]. Inferring this maze rule after the cue disappears remains open. |
| **Predict** | Translate an attempted action into an effective direction. Use a shared model to predict what that direction does to the board. | Changing the whole movement predictor erased the old mapping [V477]. An 80-weight command adapter could change the interpretation while keeping movement dynamics fixed [V478]. |
| **Learn** | Choose whether to edit the command mapping, dynamics or action policy. A mismatch by itself cannot tell us which one changed. | After learning the second reversal, the adapter predicted both outcomes on 28,082 of 28,118 conflicts. The older mapping's winning margins shrank by roughly 80% [V481]. |
| **Retain and act** | Test old controls before any refresher. Also test whether the player reaches the target. | Even with near-perfect paired movement prediction, the planner in [V480] solved only 45/288 original and 34/288 reversed mazes. Choosing good moves remained a separate problem. |

**A limit on any router.** If the board, visible cues and entire available history are identical under two different
rules, an agent has no evidence for which rule currently applies beyond its prior expectations. A new outcome can
disambiguate them. In that case, measure the cost of discovering the rule, how quickly the agent adapts and
whether the earlier rule survives.

## Open questions

The following combinations are proposals for discussion.

| Question | Existing pieces | Small comparison that would teach us something |
|---|---|---|
| Does grouping by correlated activity help a change of attention? | [Sorter](TOOLBOX.md#sorting-signals) and [sparse signatures](TOOLBOX.md#sparse-visual-signatures) | Use a single scene with two targets and change which one matters. Compare learned groups, fixed tiles and shuffled groups at the same active budget. Check each target and switch delay. |
| Can a brief cue choose a durable rule without overwriting it? | [Ordered recall](TOOLBOX.md#ordered-recall-with-recurrent-state) and [command adapter](TOOLBOX.md#context-dependent-command-adapter) | Show the lamps once, then hide them. Compare intact, reset and swapped state on identical boards. Score paired outcomes before any weight change. |
| Can the agent learn from rare failures while keeping reliable behavior? | [Moving teacher](TOOLBOX.md#moving-teacher-for-continual-learning) and [simulator queries](TOOLBOX.md#live-exploration-versus-simulator-queries) | At equal query cost, compare random queries with queries chosen by disagreement. Test common moves, wall predictions and actual maze completions. |
| Does a surprising improvement deserve more credit than a routine success? | [Eligibility traces](TOOLBOX.md#reward-timing-and-eligibility-traces) and [value targets](TOOLBOX.md#temporal-difference-learning-with-fresh-replay-targets) | With an identical policy and value estimator, compare a hit trigger with signed reward error on the same action trace. Match update magnitude. Retest without assistance. |

[Add research priorities in the toolbox](TOOLBOX.md#research-priorities) · [Back to the questions](#brain-mechanisms-and-the-research-toolbox)

[acc]: https://pubmed.ncbi.nlm.nih.gov/23889930/
[ach]: https://doi.org/10.1073/pnas.1516134113
[amygdala]: https://pmc.ncbi.nlm.nih.gov/articles/PMC5776809/
[anatomy]: https://www.hopkinsmedicine.org/health/conditions-and-diseases/anatomy-of-the-brain
[arousal]: https://pmc.ncbi.nlm.nih.gov/articles/PMC7851648/
[attend]: https://pmc.ncbi.nlm.nih.gov/articles/PMC4743819/
[awake]: https://pmc.ncbi.nlm.nih.gov/articles/PMC3215304/
[axis]: https://pubmed.ncbi.nlm.nih.gov/11301518/
[berke]: https://doi.org/10.1038/s41593-018-0152-y
[bg]: https://pmc.ncbi.nlm.nih.gov/articles/PMC5815934/
[ca3]: https://pubmed.ncbi.nlm.nih.gov/26190832/
[callosum]: https://www.ncbi.nlm.nih.gov/books/NBK448209/
[causal]: https://doi.org/10.1038/nn.3413
[channels]: https://pmc.ncbi.nlm.nih.gov/articles/PMC4524795/
[cerebellum]: https://pmc.ncbi.nlm.nih.gov/articles/PMC6340992/
[chemical]: https://www.ncbi.nlm.nih.gov/books/NBK9924/
[circadian]: https://www.ncbi.nlm.nih.gov/books/NBK546664/
[colliculus]: https://pmc.ncbi.nlm.nih.gov/articles/PMC3641825/
[column]: https://doi.org/10.1002/cne.901580304
[columns]: https://pubmed.ncbi.nlm.nih.gov/15937015/
[synaptiming]: https://pubmed.ncbi.nlm.nih.gov/9336221/
[spinedev]: https://pubmed.ncbi.nlm.nih.gov/21788513/
[neurondev]: https://pubmed.ncbi.nlm.nih.gov/27733541/
[competition]: https://pubmed.ncbi.nlm.nih.gov/30842660/
[completion]: https://www.nature.com/articles/ncomms8462
[consolidation]: https://pmc.ncbi.nlm.nih.gov/articles/PMC4526749/
[savingsstudy]: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0120644
[bahrick]: https://pubmed.ncbi.nlm.nih.gov/6242406/
[convergence]: https://pubmed.ncbi.nlm.nih.gov/34282018/
[cortex]: https://pubmed.ncbi.nlm.nih.gov/37336815/
[d1]: https://www.nature.com/articles/nature09995
[default]: https://pmc.ncbi.nlm.nih.gov/articles/PMC10524518/
[dendrite]: https://www.nature.com/articles/s41586-023-06007-6
[disrupt]: https://pubmed.ncbi.nlm.nih.gov/19816984/
[eligibility]: https://pubmed.ncbi.nlm.nih.gov/29603470/
[energy]: https://pmc.ncbi.nlm.nih.gov/articles/PMC11978587/
[frontoparietal]: https://pmc.ncbi.nlm.nih.gov/articles/PMC2441869/
[glia]: https://pubmed.ncbi.nlm.nih.gov/24122821/
[glucocorticoid]: https://doi.org/10.1073/pnas.0601874103
[grid]: https://www.nature.com/articles/nn.3466
[guided]: https://pubmed.ncbi.nlm.nih.gov/26777274/
[hearing]: https://www.ncbi.nlm.nih.gov/books/NBK10906/
[hpa]: https://pmc.ncbi.nlm.nih.gov/articles/PMC4867107/
[hpa-feedback]: https://pmc.ncbi.nlm.nih.gov/articles/PMC3854162/
[hypothalamus]: https://www.ncbi.nlm.nih.gov/books/NBK279126/
[interoception]: https://pmc.ncbi.nlm.nih.gov/articles/PMC8054704/
[inverted]: https://www.nature.com/articles/nn1846
[layer4]: https://pubmed.ncbi.nlm.nih.gov/11502397/
[lc]: https://doi.org/10.1038/s41586-022-04782-2
[ltp]: https://www.ncbi.nlm.nih.gov/books/NBK3912/
[maps]: https://pmc.ncbi.nlm.nih.gov/articles/PMC2655105/
[md]: https://pubmed.ncbi.nlm.nih.gov/28467827/
[meta]: https://www.nature.com/articles/nrn2356
[modulation]: https://pubmed.ncbi.nlm.nih.gov/23040802/
[motor]: https://www.ncbi.nlm.nih.gov/books/NBK10805/
[motorcortex]: https://nba.uth.tmc.edu/neuroscience/m/s3/chapter03.html
[movement]: https://www.ncbi.nlm.nih.gov/books/NBK11050/
[norm]: https://www.nature.com/articles/nrn3136
[ofc]: https://pmc.ncbi.nlm.nih.gov/articles/PMC5044873/
[pc]: https://pubmed.ncbi.nlm.nih.gov/38030100/
[pet]: https://doi.org/10.1016/j.cub.2015.12.062
[pfc]: https://pmc.ncbi.nlm.nih.gov/articles/PMC8617291/
[pulvinar]: https://pubmed.ncbi.nlm.nih.gov/22879517/
[pulvinar-causal]: https://pubmed.ncbi.nlm.nih.gov/26748092/
[reaching]: https://pubmed.ncbi.nlm.nih.gov/17507504/
[reactivate]: https://pmc.ncbi.nlm.nih.gov/articles/PMC6173724/
[relay]: https://pmc.ncbi.nlm.nih.gov/articles/PMC11358609/
[retina]: https://www.ncbi.nlm.nih.gov/books/NBK10789/
[retinotopy]: https://pubmed.ncbi.nlm.nih.gov/9448245/
[rpe]: https://pubmed.ncbi.nlm.nih.gov/10195164/
[scaling]: https://pmc.ncbi.nlm.nih.gov/articles/PMC2834419/
[separation]: https://pubmed.ncbi.nlm.nih.gov/27445136/
[sequence]: https://pubmed.ncbi.nlm.nih.gov/24657967/
[serotonin]: https://doi.org/10.1016/j.cub.2021.12.006
[shortlong]: https://pmc.ncbi.nlm.nih.gov/articles/PMC3246590/
[shortplastic]: https://pmc.ncbi.nlm.nih.gov/articles/PMC3385958/
[silent]: https://pubmed.ncbi.nlm.nih.gov/26051384/
[sleep]: https://www.nature.com/articles/nn.4119
[smell]: https://pubmed.ncbi.nlm.nih.gov/19800366/
[somatic]: https://www.ncbi.nlm.nih.gov/books/NBK10950/
[streams]: https://pubmed.ncbi.nlm.nih.gov/27615805/
[stress]: https://doi.org/10.1037/bul0000100
[striatum]: https://pmc.ncbi.nlm.nih.gov/articles/PMC4526748/
[systems]: https://pmc.ncbi.nlm.nih.gov/articles/PMC4355270/
[temporal]: https://pubmed.ncbi.nlm.nih.gov/24607234/
[threefactor]: https://pmc.ncbi.nlm.nih.gov/articles/PMC4717313/
[timecells]: https://pubmed.ncbi.nlm.nih.gov/33109718/
[trn]: https://pubmed.ncbi.nlm.nih.gov/26503050/
[value]: https://www.nature.com/articles/s41583-022-00589-2
[working]: https://pubmed.ncbi.nlm.nih.gov/28063661/

[S10]: thalamus-sorter/00010-image-saccades/README.md
[S14]: thalamus-sorter/00014-knn-convergence/README.md
[S27]: thalamus-sorter/00027-homeostatic-fatigue-column/README.md
[F20]: llm-fundamentals/00020-fact-memorization/README.md
[F21]: llm-fundamentals/00021-fact-retention/README.md
[V25]: visual-motor-agent/00025-long-life-memory/README.md
[V36]: visual-motor-agent/00036-touch-world-egocentric/README.md
[V94]: visual-motor-agent/00094-flexible-layer/README.md
[V99]: visual-motor-agent/00099-full-dose/README.md
[V152]: visual-motor-agent/00152-carried-state/README.md
[V189]: visual-motor-agent/00189-futures/README.md
[V202]: visual-motor-agent/00202-energy/README.md
[V206]: visual-motor-agent/00206-sparse-routing/README.md
[V208]: visual-motor-agent/00208-motion/README.md
[V211]: visual-motor-agent/00211-correction/README.md
[V263]: visual-motor-agent/00263-fragments/README.md
[V265]: visual-motor-agent/00265-priming/README.md
[V266]: visual-motor-agent/00266-loop/README.md
[V288]: visual-motor-agent/00288-interval/README.md
[V320]: visual-motor-agent/00320-veto/README.md
[V390]: visual-motor-agent/00390-lagfive/README.md
[V403]: visual-motor-agent/00403-salience/README.md
[V409]: visual-motor-agent/00409-cursor-return/README.md
[V424]: visual-motor-agent/00424-click-boost/README.md
[V425]: visual-motor-agent/00425-eligibility/README.md
[V428]: visual-motor-agent/00428-click-dip/README.md
[V432]: visual-motor-agent/00432-long-teachers/README.md
[V433]: visual-motor-agent/00433-detour-context/README.md
[V452]: visual-motor-agent/00452-paired-moves/README.md
[V453]: visual-motor-agent/00453-wall-moves/README.md
[V463]: visual-motor-agent/00463-live-maze/README.md
[V471]: visual-motor-agent/00471-dream-lessons/README.md
[V472]: visual-motor-agent/00472-code-distance/README.md
[V473]: visual-motor-agent/00473-latent-dreams/README.md
[V477]: visual-motor-agent/00477-control-switch/README.md
[V478]: visual-motor-agent/00478-command-adapter/README.md
[V479]: visual-motor-agent/00479-equal-lamps/README.md
[V480]: visual-motor-agent/00480-centered-lamps/README.md
[V481]: visual-motor-agent/00481-second-rule/README.md
