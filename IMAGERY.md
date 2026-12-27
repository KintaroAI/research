# Perception, imagery and inner speech

**Working hypothesis 3 · 2026-12-27** · [Brain map](BRAIN.md#cortex-and-sequence) · [Thalamus](THALAMUS.md#attention-by-similarity) · [Toolbox](TOOLBOX.md#shared-tokens-and-missing-senses)

Imagine an apple with a sticker facing you. Turn the apple half a turn around its upright axis.
**Can you tell where the sticker went? Did you see the apple turn in your mind?**

Someone can answer “the sticker is on the far side” without seeing a moving apple. They might keep
track of the sticker's position, reason from the meaning of a half turn, or experience a vivid rotation.
The answer alone leaves all three possibilities open.

## The proposed loop

The idea is that systems which repeatedly work together learn to predict one another. While we speak,
a plan to move the lips and tongue precedes a familiar sound. Hearing part of a word can in turn
prepare a likely ending. With practice, one part of this exchange might run internally and supply
the next part with a useful input even while the mouth stays still.

Consider silently trying out a sentence. You prepare a phrase, anticipate how it will sound, notice
an ambiguity and try another ending. **The consequence of one unspoken action becomes the context
for the next.** This is one possible way a thought could develop over several passes. Other thoughts
might develop through changes in spatial relationships, action plans or concepts.

The [column hypothesis](CORTICAL_COLUMNS.md) asks which groups respond. The [thalamus hypothesis](THALAMUS.md)
asks which signals reach them together. Here the question is **what comes back**.

| What the returning signal does | Example | What to look for |
|---|---|---|
| Selects | Look for the apple among other fruit. | Which available signal gets more weight? |
| Completes | Hear the likely consonant in a noisy word. | Does the interpretation change when the sensory evidence stays fixed? |
| Simulates | Turn the apple or rehearse a phrase without acting. | Can the system predict the next state with no new observation? |
| Corrects | See the sticker sooner than expected and revise the estimate of the turn. | Can new evidence overturn the internal prediction? |

Whether a person experiences a picture or a voice is a further question. In software we can test which
information is present, which pathways use it and what a decoder can reconstruct. None of these measures
establishes subjective experience.

## What the rotating apple tells us

**Visual aphantasia** describes little or no voluntary experience of visual imagery. **Phantasia** here
refers to the capacity to visualize, with **hyperphantasia** at the unusually vivid end. The labels
describe experience and leave room for different mechanisms. [Review of imagery vividness][review]

- **Spatial reasoning can survive.** In two mental rotation tasks involving blocks and human figures,
  the aphantasia group took longer on average and made fewer errors. They more often described analytic
  strategies. An individual answer cannot identify the strategy. [Kay et al.][rotation]
- **Vividness relates to communication between regions.** In a study of 24 people with aphantasia,
  25 with hyperphantasia and 20 in the middle range, prefrontal and visual activity at rest was more
  strongly correlated in the hyperphantasia group than in the aphantasia group. A separate imaging
  study linked trial-to-trial vividness to estimated feedback into early visual cortex. Correlations
  and model estimates leave the cause open. [Milton et al.][extremes] · [Dijkstra et al.][coupling]
- **Information can arrive without a reported picture.** Blindfolded participants with aphantasia
  listened to sounds and reported no image. Activity in primary visual cortex still carried enough
  information to distinguish the sounds above chance. In that study decoding fell to chance when
  participants deliberately tried to visualize the sounds. In another task researchers could identify
  what people with aphantasia tried to picture, but the pattern learned from actual vision did not
  transfer to the imagery attempt. The task and the way information is represented both matter.
  [Cabbai et al.][sounds] · [Chang et al.][decoding]
- **The senses can differ.** Surveys found people with little imagery across several senses and others
  with preserved auditory imagery despite absent visual imagery. A question about an apple cannot tell
  us whether someone hears an inner voice. [Dawes et al.][senses]

For our design, a useful possibility is that a cue can guide selection even when it produces little
sensory detail. In a search experiment, a color associated with a target drew attention even among
participants reporting aphantasia. [Attention and imagery study][attention]

## Same evidence, different experience

The examples change different parts of the input. That distinction matters when designing a test.

| Example | What stayed fixed and what changed | What we can infer |
|---|---|---|
| Blind spot | With one eye viewing, there is no retinal sample at the optic disc. A narrow rim of color or texture around it can make the region appear filled. [Blind spot study][blindspot] | Local surroundings can support completion. This example alone gives little reason to assume a detailed internal painting of the entire scene. |
| Color | Hold the central patch fixed and change the hue around it. The patch can appear to shift away from the surrounding hue. [Color induction study][color] | The central stimulus is identical, while the whole retinal image changes. Local comparisons can contribute. |
| Speech | Replace the distinguishing consonant in *faster* and *factor* with noise. Listeners could hear different words on repetitions of the same ambiguous recording. Earlier frontal activity predicted the report, and auditory cortical activity tracked the perceived sound. [Leonard et al.][speech] | The physical recording can stay identical. A separate experiment changed the written cue before degraded speech and found that matching text increased perceived clarity. [Sohoglu et al.][prior] |

**Do automatic effects survive aphantasia?** A study compared seven visual illusions. Only one showed a
significant reduction in the aphantasia group across both comparison groups. In that illusion, called
*neon color spreading*, color seems to spread into an area between colored lines. A follow-up confirmed
weaker spreading on average, with similar performance on control color adjustments. The other six results
leave room for smaller differences. The study did not test the natural blind spot. [Keogh et al.][illusions]

## Inner speaking and inner hearing

Try silently saying a word, then recall how someone familiar says it. The first can involve the sense of
forming the word. The second can bring back pace, pitch or accent. Both may occur in the same thought.

Three observations bear on how these systems might learn to communicate.

1. **Production and listening recruit different processes to different degrees.** In 31 people, the part
   of motor cortex controlling the lips was more excitable during instructed inner speaking than inner
   hearing, especially for a syllable requiring the lips. [Nalborczyk et al.][inner]
2. **Rehearsal can bias hearing.** When people categorized sounds between *ba* and *da*, imagining
   speaking a syllable shifted judgments toward it more than imagining hearing it. [Speech imagery study][syllable]
3. **Practice can change perception.** People who learned to compensate for a mechanical disturbance to
   their jaw while speaking subsequently changed how they classified speech sounds. The larger the motor
   adaptation, the larger the perceptual change. [Nasir and Ostry][learning]

These findings support interaction and learning. The proposal that repeated exchanges generate some
trains of thought goes further. People also describe moments of definite thought without experienced
words or images. Such reports tell us how thinking feels and leave its underlying code open.
[Sampling everyday experience][thought]

The [communication proposals](COMMUNICATION.md) turn this idea into two software tests. Can a speaker
improve through hearing its own words? Can two predictors develop a useful vocabulary from scratch?

## What the models already show

The [original research plan](visual-motor-agent/ARCHITECTURE.md) raised this question under *Imagery*
and *Expectation passed between pieces* in section 13. Two later results help separate what to measure.

| Experiment | Result | Open question |
|---|---|---|
| [Words and vision, vm-00070][V70] | Once the last visible frame had left the eight-tick context, agents given meaningful descriptions averaged 3.4 poison contacts per 1,000 ticks versus 16.8 with shuffled descriptions. When vision returned, both groups showed the same small average reduction in error over the named object when text was available. | Words helped action. We found no clear extra benefit to reconstruction. The teacher supplied only 16 descriptions, and few test ticks were fully beyond the visible history. What did the visual part actually receive? |
| [Maze prediction, vm-00473][V473] | Starting from one encoded board, the predictor advanced an internal state through 32 scripted moves. In 860 of 864 sequences, every decoded board had the right cursor, walls and target. Decoding served only to inspect the predictions. | A picture was recoverable even though the predictor never needed to render one for the next step. The test used static mazes, one seed and no target resets. |

**A useful prediction, a recoverable picture and a picture used in computation are three different results.**
Disconnecting a decoder that was only ever used for evaluation tells us nothing about the value of feedback.

## One scene with different expectations

**Proposed test, unrun.** Extend the original priming idea with the word and vision setup of [vm-00070][V70].
The original teacher always told the truth in the meaningful condition. A model that learned to trust
it completely has good reason to be surprised by a lie. For this test, let the model first experience
an informative but occasionally mistaken teacher. Record the cue reliability. Use the same saved model
state for each branch and keep weights fixed during evaluation.

1. Hold the object and its location fixed. Prepare a clear view, a partly obscured view and a fully
   hidden view. For each view, replay identical pixels after a correct word cue, a misleading cue and
   a neutral cue. Balance food and poison, locations and cue frequency. Keep the cue separate from vision.
2. Before the action, record the predicted object type, predicted pixels over the hidden region and
   proposed movement. Use a separate frozen reader trained on clear, uncued views to ask whether the
   visual state now resembles a seen object. A failed reader may also mean a change of code.
3. Swap only the message from the word processor to the visual processor between the two opposite cues.
   Keep the direct word contribution to action fixed. Then interrupt only the return path from vision
   to the word processor. Compare one pass with repeated exchange. Give a control the same number of
   passes with the return message held at its first value.
4. Reveal the object clearly. Count how many observations it takes to abandon a wrong cue. Check whether
   extra passes amplify an initial mistake even when no fresh evidence arrives.

A cue that changes only movement can still be useful. A change in the visual prediction before movement
would show where the cue reached. A benefit from the return path beyond the first pass would support
the stronger proposal about dialogue between systems. The most informative failure would be a model
that becomes more confident with every internal pass and takes longer to accept a clear contradiction.

Suppose the words “poison left” led vision to predict an object on the left. If the word processor
reads back that predicted location, it has heard its own guess a second time. The [common sorter](THALAMUS.md#the-proposed-loop)
could treat both signals alike when learning which channels belong together. A system judging confidence
would still benefit from tracking whether any independent evidence had arrived.

[review]: https://pubmed.ncbi.nlm.nih.gov/38548492/
[rotation]: https://pubmed.ncbi.nlm.nih.gov/38657474/
[extremes]: https://pubmed.ncbi.nlm.nih.gov/34296179/
[coupling]: https://pubmed.ncbi.nlm.nih.gov/28720781/
[sounds]: https://pubmed.ncbi.nlm.nih.gov/39419033/
[decoding]: https://pubmed.ncbi.nlm.nih.gov/39798565/
[senses]: https://pubmed.ncbi.nlm.nih.gov/38029861/
[attention]: https://pubmed.ncbi.nlm.nih.gov/37967476/
[blindspot]: https://pubmed.ncbi.nlm.nih.gov/17034833/
[color]: https://pubmed.ncbi.nlm.nih.gov/26401624/
[speech]: https://pmc.ncbi.nlm.nih.gov/articles/PMC5187421/
[prior]: https://pubmed.ncbi.nlm.nih.gov/22723684/
[illusions]: https://pubmed.ncbi.nlm.nih.gov/41400323/
[inner]: https://pubmed.ncbi.nlm.nih.gov/37922641/
[syllable]: https://pubmed.ncbi.nlm.nih.gov/31481396/
[learning]: https://pubmed.ncbi.nlm.nih.gov/19884506/
[thought]: https://pubmed.ncbi.nlm.nih.gov/18258456/
[V70]: visual-motor-agent/00070-two-senses/README.md
[V473]: visual-motor-agent/00473-latent-dreams/README.md
