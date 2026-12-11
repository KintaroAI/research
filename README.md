# KintaroAI Research

Experimental research artifacts for AGI development.

## ⚠️ Security Warning

**DO NOT commit API keys, credentials, tokens, or sensitive data to this repository.**

- Use environment variables or `.env` files (gitignored)
- Use credential managers or secret vaults
- Review your commits before pushing

## Topics

State as of 2026-12-08. Each topic's README has its own progress table, one row per experiment.

| Topic | Question | Experiments | State |
|---|---|---|---|
| [visual-motor-agent](visual-motor-agent/README.md) | What does a small agent learn about its own actions from prediction alone? Can one universal next-token model see, predict and act, learning online in one life? | 149 (vm-00001 to vm-00150) | **Active** since 2026-10-23. The default agent eats 71.6 food and 8.3 poison per 1k ticks in its food world and returns .68 of the balls in Breakout after 60k ticks. Against DreamerV3 it is ahead in the food world and behind in Breakout (vm-00108). vm-00116 found why it misses in Breakout: its label barely orders the candidate moves. A policy-gradient actor in place of its instinct learned neither world (vm-00115), and a move decided every 4 ticks and held is chosen better but plays a little worse (vm-00118). Weights taken from one world into the other transfer one way (the food world helps Breakout, Breakout hurts the food world) and lose the old world's play within 10k ticks (vm-00117). Since 2026-11-26 the world model comes first, and for now it only watches. The model that only watches predicts the scripted Breakout court well (next-frame skill .667, a hit forecast with an area under the curve of .996) and moving discs half as well (.337); its dream holds the ball for 9.1 ticks and a disc for 3.0 to 3.9, where a straight line through the last two frames holds a disc for 10; decoded with the expected value it loses the ball by the fourth tick (vm-00119). One transformer on the whole frame, with a quarter of the parameters, predicts both watched worlds better than the four quarter transformers (vm-00120): in the court the next-frame skill is .759 against .667, in the disc world a food disc is still in place at the 4th dreamed tick in .666 of the dreams against .438. Trained on its own dreamed frames (vm-00121) that transformer holds the court's ball for 16.2 dreamed ticks against 10.8; it dreams the discs of its own life better and discs it has never seen no better. Lives of 200k ticks (vm-00122, one seed an arm) keep improving on what the life knows (the court's ball held for 16 dreamed ticks against 9 at 60k, 26 against 15 with self-forcing) and not on discs it has never seen, so the watched disc world gets variety next. Shown its own prediction mixed into half the pixels of every frame (vm-00123, the owner's idea, one seed an arm) the transformer holds the court's ball as long as with self-forcing (15 dreamed ticks at 60k), dreams the discs worse, and its long dream still loses the ball. With .7 of the pixels from its prediction, or with a fifth of them a random grey (vm-00124), it does no better: the ball held for 12 and 11 dreamed ticks. A dream that rolls dice (vm-00125: each pixel picks one of its predicted greys by chance, with a temperature) serves the ball: 3 to 20 balls in 32 long dreams where the sharp decoding serves none, at little cost for the lives that lived with the mix. A life that never sees (vm-00126: black frames in, the real frame only as the target) paints the scenery, and without replay the court's paddle near its place. Given a clock for an input instead (vm-00127: every pixel a counter with its own step) and memory in its updates, the life is in the weights: replayed in memory's chunks the frozen model paints the court's paddle within 2 px of its place at .726 of the life's ticks and the food discs at .390, never the ball, and given the clock as the life acts it recalls one tick of eight. Given its own output instead (vm-00128: a life that only dreams), the dream does not come into step with the world: it follows the court's paddle worse than the black life (within 2 px in .315 of the pictures against .540) and stands still when learning stops. With a few real pixels in that dream and memory in the update (vm-00129) it comes into step: at 10 real pixels in a hundred the court's paddle is within 2 px in .927 of the pictures and the ball in .217 of those of the life's last third; without memory the real pixels do nothing. With vm-00094's fast weights (vm-00130) the dream comes into step without any real pixel: the paddle within 2 px in .776 of the pictures (.928 in the life's last third), and the disc world's discs are painted for the first time by a model that never sees; with memory in the update only a trace. With input tokens that learn by backprop (vm-00131, the owner's idea) one disc life of seven comes alive: its tokens carry the present, a food disc within 2 px in .525 of the pictures with the weights frozen; in the court most of the step stays the weights'; a dream with no learning and no correction leaves the world's course within 4 ticks. Corrected once instead of at every update (vm-00132, the owner's idea) the tokens bring the dream into step in nine pictures of ten with the weights frozen, and the true dream begins to carry the discs on: after 300k ticks a food disc is held at dreamed tick 4 in .614 of the dreams. The correction itself cannot be predicted from the model's own dreams (vm-00133: at most .018 of its variance), so a dream cannot give it to itself; its discs go too slowly (.89 of the true way by dreamed tick 4 at 300k ticks). A PyTorch model beside the universal one (vm-00134, the owner's idea: a CNN takes each frame to a code, a transformer sees only the codes and dreams in them) is level with the one transformer on patches at the next frame and dreams longer: the court's ball held in most dreams for 12 ticks against 9, things at their true pace, long dreams that serve balls. With every number of that code rounded to a few levels (vm-00135, the owner's word) the court's ball is held for 18 to 22 ticks and the long dream serves balls with hardly a stray one; in the disc world the dream is as good as before and cleaner, and the next frame is worse. A rounded code whose predictor also learns from the painted picture (vm-00136) no longer lets its dreamed discs fade and holds the poison more often, but two runs of one life differ by more than the gain looked for in the food; two independent reviews found that in the disc world such a dream of one stretch differs with the device and the batch. Since 2026-11-29, with the owner's word, one focus: the precision of motion in the dream. vm-00137 (existing weights, no new life) read where a dreamed disc is to a fraction of a pixel: it is not lost but misplaced (every model off its heading by .30 to .39 px a tick, a ruler through the last two frames by .08), the frame code keeps the disc's place to .03 px and the predictor does not use it, the error is there at the first dreamed tick and grows, and a longer history does not help. vm-00138 then put a loss on dreamed ticks 2 to 8 into the code model's training (seed 1 in two runs an arm, seed 2 in one): with the gradient passed back through the dream it is the largest gain so far in how long a dreamed food disc is held, on both seeds and on discs the lives have never seen. The food is held in most dreams for 9 ticks against 5, 5 and 6 (the ruler 10), its heading is off by .18, .21 and .22 px a tick against .35, .32 and .36, and next-frame skill on the exam does not pay; how much of the gain comes without the gradient is not settled (a control without it takes three quarters of the heading's gain on seed 1 and .38 on seed 2's one run), and with the gradient a dream of 200 ticks keeps its food discs to its end on both. vm-00139 (2026-11-30) brought that loss to the universal model in the form its dream allows, without a gradient (a dreamed copy of every replayed window, 8 real ticks before 8 dreamed ones in a window of 16; seeds 1 and 2, one run a life): the transfer did not come. The exam's food is off its heading by .328 and .454 px a tick against the baseline's .295 and .423 and held for 7 and 4 ticks against 7 and 5, and next-frame skill pays; at 60k ticks the poison is ahead on both seeds (held for 10 ticks against 8 and for 8 against 7). The longer window alone gains on seed 1 and for the poison on both seeds, and a cheap form with 1 to 3 dreamed steps gains on seed 1 and misses the line on seed 2 by .003; no life holds the exam's food longer than 7 and 5 ticks. vm-00140 (2026-11-30; the owner's idea) put a CNN in place of the transformer in the line of vm-00131 and vm-00132: a net that is given only its own dreamed frames, whose state backprop corrects at every tick. It is in step with the world while it lives on both seeds (a food disc within 2 px in .99 of its pictures) and with its weights frozen once the correction's step size is held; its own frozen dream holds on one seed of two. The same small CNN shown real frames keeps the exam's food in place for 9 to 10 dreamed ticks and the poison for 10 to 11, the food's heading off by .16 to .22 px a tick, with no loss on dreamed ticks; its frames on new discs are worse than the best model's. vm-00141 (2026-11-30) is the first step toward the owner's time model (one tick about 1 ms, so the worlds move far slower per tick): the disc world slowed 4 and 16 times, the dream judged at equal distance. Both models' dreams break (the CNN's food held for 9, 4 and 1 ticks, the transformer's for 5, 2 and 1), because a rolled tick loses as much as before while the disc's step is 4 and 16 times smaller; a window 4 times longer does not mend the CNN's food and brings back a part of the transformer's; slowed 16 times a dream rolled on sharp frames has nowhere to keep a part of a pixel, and the slowed lives were still changing at 60k ticks. vm-00142 (2026-12-01) ran the CNN slowed 4 times a second time and for as much world time (240k ticks), every checkpoint scored: with a window of 32 ticks the food is dreamed as in the world not slowed from about 130k ticks on (held for 8.2 ticks against 7.8), with the window of 8 ticks it levels off at about 5; three runs of a slowed life show that vm-00141's "nothing for the CNN's food" from the longer window was one run; one checkpoint of this CNN swings by up to 4 ticks, the same in two runs; and a part of its heading error is a drift that all dreamed discs of a kind share, tied to the moment of the life. vm-00143 (2026-12-01) asked which window a slowed world needs, with four more windows for 240k ticks: 16 consecutive ticks do as well as 32 for the food (held for 8.25 ticks against 8.33), and frames spread over as many ticks do not (8 frames hold it for 5.2 to 5.5 ticks whatever they span); an independent reader found where that is lost, on food discs smaller than the life's own two, where only the lives with 16 or more consecutive frames hold the food (8.3 and 8.6 ticks against 3.7 to 5.6); whether small discs or unseen sizes are the matter is not told apart. vm-00144 (2026-12-01) asked whether the transformer keeps learning in that slowed world or reaches a plateau (the owner's question), with a window of 16 ticks and its window of 8 for 240k ticks, every checkpoint scored: no plateau was reached (by the reading set beforehand the life with 16 ticks is still learning at its end: the exam's food held at dreamed tick 8 in .347 of the cases in its last quarter against .289 in the third, and the step repeats on two exams of other discs), though whether the food still rose at the very end cannot be read and its level is not seen; it holds the food for 5.8 ticks over its last quarter where the CNN with 16 frames in the same world is level at 8.0 to 8.5; the window of 16 ticks is far ahead of the window of 8 (5.5 ticks against 2.7), and the checkpoints of the lives of one seed swing together, so another seed says more than a second run. vm-00145 (2026-12-03) ran that life for 480k ticks on seed 2 (the owner's word) and on seed 1: on neither seed did the last 120k ticks add more than a few hundredths to the share of the exam's new food discs held at dreamed tick 8: seed 1 .401, then .393 by the quarters of its second half (−.008 ± .015; .010 ± .017 and −.009 ± .014 on two exams of other discs), "a plateau" by the plan's words, at 7.0 ticks; seed 2 .203, then .223 (.019 ± .010), "not settled" by the plan's rule, 4.7 ticks at its end, its finer count (0.25 ± 0.10 ticks a quarter) and its poison still rising; the two steps cannot be told apart (.028 ± .018), and both lives are far under vm-00143's CNN with 16 frames (.545, 8.3 ticks; a ruler .590); a life's level on this exam is a mean over disc sizes, set in good part by its own two food discs, and what a life goes on learning is the sizes near them (seed 2, own discs 8.8 and 8.9 px: 6.3 ticks on the exam's discs under 9 px in its last quarter, still rising, and about 2 on those a pixel and more larger; seed 1, own 9.5 and 10.9 px: 0.87 ± 0.18 ticks gained after 240k ticks on the discs of 9 px or more and nothing on the smaller); on exams of one food size each the loss is on both sides of a life's own sizes, so by every count here vm-00143's question (small discs or sizes not seen) goes to the sizes; by the project's reader vm-00143's CNN with 16 frames holds the sizes nearly alike (8.1 and 8.6 ticks) and seed 1's transformer over its last quarter is 2.07 ± 0.34 ticks behind it on the exam's 14 discs under 9 px and 0.84 ± 0.34 on the 18 larger; but the CNN holds a small new disc by repainting it to about its own size (1.55 px larger by dreamed tick 8, the transformer 1.09), which that reader forgives (found by the second reader): by the centre of what is painted the CNN holds the smaller discs for about a tick fewer than the larger (6.94 ticks against 8.21) and its lead is 1.07 ± 0.33 ticks against 1.39 and .101 ± .036 at dreamed tick 8 against .162, about half on an exam of small discs; about two thirds of the distance still lies on the smaller discs, two fifths of it would go if they were held as the larger are, and at equal ticks the CNN was two ticks ahead on every size; no CNN was run for 480k ticks or on seed 2 in the slowed world. Masked attention (vm-00146, 2026-12-08, the owner's word: "lets do masking"): a mask on the attention of earlier ticks, a tube around the place a token predicts (`model.attn_tube`), costs the dream in both lives by the rule set beforehand (the exam's new food discs held at dreamed tick 8 in .304 of the cases with a tube of 3 x 3 patches and .263 with one patch over the last 60k ticks, against .347 and .373 without a mask; firm with one patch, about .05 with an uncertainty of the yardstick's order with 3 x 3), in the pace of a dreamed disc and in food discs lost outright, while the next frame is level and the masked lives are ahead in their first 60k ticks; computing only the allowed pairs gives the same model and saves little (an update at a window of 16 ticks 38.4 and 30.2 ms against 39.1; at 32 ticks 114.8 and 80.3 against 153.3; about half the memory); reading fewer earlier ticks (`model.attn_ages`) makes an update grow with the window and not its square, and is timed and not lived; one slow stage found and replaced made every model's update a sixth faster. Movement tokens (vm-00147, 2026-12-09, the owner's idea: "there can be multiple bottlenecks ... another set is movement"): a movement code a cell beside vm-00135's rounded frame code, predicted and fed back as tokens by the same transformer, in the disc world slowed 4 times: by the rule set beforehand no difference is read, on a number that sits at the floor for this model (the food held at dreamed tick 8: .031, .049 and .062 against .023, .027 and .017); read beside it, with each number's most probable level the dream without the tokens slows to a stop and with them a dreamed disc keeps more of its speed on both seeds (held for 2.86, 3.30 and 3.40 dreamed ticks against 2.47, 2.57 and 2.21); the stop is the decoding's (the independent reader's find): dreamed with dice the same weights without the tokens hold the food for 4.18, 4.33 and 3.75 dreamed ticks, and with them for 4.72, 5.23 and 4.93, so the tokens add about half a dreamed tick to a good tick with either decoding; with the movement numbers set to "nothing moved" at the exam the same weights' dream stands still; both arms are far from the transformer on patches (5.8 ticks) and the CNN (8.25). The movement code at full speed (vm-00148, 2026-12-09, the owner's word): the same model at 60k ticks in the disc world and the Breakout court, with a control whose code is as wide and has no movement eye: by the rule set beforehand the movement code helps the disc world's dream with both decodings (the food held at dreamed tick 8: .397, .354 and .343 against .272, .276 and .294), firmly on seed 1, where the control gains nothing, and by a near tie on seed 2, which a second throw of the dice undoes (the independent reader's find); one tick ahead the gain is the movement eye's on both seeds; in the court no difference is read; the food is held in most dreams for 6.00, 5.67 and 5.33 whole ticks against 4.67, 5.17 and 5.00, a ruler 10. One net both ways (vm-00149, 2026-12-10, the owner's idea): a net with one set of weights, run from pictures to 768 numbers and back, never given a frame: the 768 numbers are carried from tick to tick and changed only by the gradient of the painting's error. The world comes into them within a few thousand ticks, sooner than in the same net given the frames; as built the lives lose the step again (units that shut are the likely cause, shown with the weights frozen and not for a life); with learning off a sound state goes on encoding real frames for 10,000 ticks (the court's paddle within 2 px in .945 of them) and does not run ahead of them: nothing moves it forward in time, and the net run forward is no encoder by itself. One frame and one movement image (vm-00150, 2026-12-11, the owner's idea): a small CNN that sees is given the present frame and one picture of the movement, made from the frames by fixed arithmetic, in place of its window of 8 frames. With a trail (the frame less a fading average of the frames before) its dream holds the slow discs far better than with the plain difference of two frames (at dreamed tick 8 in .636, .639 and .608 of the cases against .285, .253 and .305) and a little under 8 frames (.685, .674 and .726); for the fast discs and the court's ball the 8 frames are not replaced; the net can paint the next movement image too, but a dream must be fed the one computed from its dreamed frames. |
| [thalamus-sorter](thalamus-sorter/README.md) | Can neurons be arranged so that correlated ones become neighbours, from their temporal signals alone? | 27 (ts-00001 to ts-00028) | Parked. A pixel layout is recovered from correlation alone (97–98% of neighbours within 5 px at 80 x 80, ts-00010); clusters are wired to columns in a feedback loop with a forage benchmark (ts-00020 to ts-00027). Last: bottleneck codes on the plane (ts-00028, 2026-11-14). |
| [column](column/README.md) | Can a small cell learn categories online with local Hebbian rules and no backprop (a cortical minicolumn model)? | 16 (00001 to 00016) | Parked since 2026-03-18. The cell separates 4 clusters at NMI 0.97 and learns temporal co-variation; stacking by receptive fields or time scales helps, a recurrent ring does not. |
| [llm-fundamentals](llm-fundamentals/README.md) | How do transformer language models work, learned by implementing GPT-2 training in raw CUDA/C? | 22 (00001 to 00021) | Parked since 2026-11-12. A self-contained CUDA trainer, banded sparsity, grokking on mod 97, and fact memory: 2 to 21 showings to learn a fact, forgotten within a few thousand steps (00020, 00021). |

Plans: [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md) is the routed-prediction plan of March 2026; its phases have not been run as written. The plan being followed in `visual-motor-agent` is section 13 of its [`ARCHITECTURE.md`](visual-motor-agent/ARCHITECTURE.md); since 2026-11-26 its section 15 comes first: the world model, its dream and its memory, measured by numbers that do not depend on the model's parts.

## Repository Structure

```
research/
├── README.md                          # This file
├── CLAUDE.md                          # Guidance for Claude Code: state of the repository, conventions, doc upkeep
├── RESEARCH_PLAN.md                   # The routed-prediction plan (March 2026)
├── visual_motor_learning_*.md         # The starting plans of visual-motor-agent
├── topic-name/                        # Research topic (e.g., visual-motor-agent)
│   ├── README.md                      # Topic overview, current state, progress table
│   ├── CLAUDE.md                      # How to work in the topic (llm-fundamentals: the root CLAUDE.md)
│   ├── dev/                           # Active development: code, configs, tests
│   ├── tasks/                         # Numbered task plans, written before implementing
│   └── 00001-experiment-name/         # Individual experiment
│       ├── README.md                  # Experiment report
│       ├── Makefile                   # Reproduces the experiment
│       └── images/                    # Small PNGs for the README (optional)
└── _templates/                        # Templates for new topics/experiments
```

Source code is not copied into experiment directories: the git tag of each experiment preserves it. Outputs (checkpoints, logs, videos) live in `~/data/research/<topic>/`, outside the repo.

## Topic README Template

Each research topic folder should have a README.md with:

1. **Objective** — What are we trying to achieve?
2. **Hypothesis** — What do we believe and why?
3. **Success Criteria** — How do we know if we succeeded?
4. **Background** — Relevant papers, prior work, context
5. **Setup** — Environment, dependencies, hardware requirements
6. **Progress** — Summary of experiments and findings, one table row per experiment
7. **Open Questions** — What we still don't know

An active topic also keeps a dated **Current state** section near the top.

## Experiment README Template

Each experiment folder (e.g., `00001-baseline-transformer`) should have a README.md with:

1. **Date** — When the experiment was conducted
2. **Goal** — What specific question does this experiment answer?
3. **Method** — What was the approach/setup?
4. **Configuration** — Key hyperparameters, settings
5. **Results** — What happened? Include metrics, plots
6. **Conclusions** — What did we learn?
7. **Next Steps** — What should follow from this?

## Experiment Naming Convention

```
NNNNN-short-descriptive-name
```

- `NNNNN` — 5-digit zero-padded sequential number (00001, 00002, ...)
- `short-descriptive-name` — Lowercase, hyphen-separated, concise

Examples:
- `00001-baseline-gpt2-small`
- `00002-linear-attention-test`
- `00003-thalamic-sorting-sim`

## Creating a New Topic

```bash
mkdir -p topic-name
cp _templates/TOPIC_README.md topic-name/README.md
# Edit the README with your topic details
```

Add the topic to the Topics table above and to the table in `CLAUDE.md`.

## Creating a New Experiment

```bash
cd topic-name
ls -d [0-9]* | sort -V | tail -1                 # the last number used; take the next one
mkdir NNNNN-experiment-name
cp ../_templates/EXPERIMENT_README.md NNNNN-experiment-name/README.md
cp ../_templates/EXPERIMENT_MAKEFILE NNNNN-experiment-name/Makefile
# Edit the README with your experiment details
```

The full workflow (plan, run, write up, tag) is [`llm-fundamentals/dev/EXPERIMENT_PROTOCOL.md`](llm-fundamentals/dev/EXPERIMENT_PROTOCOL.md). Add the experiment's row to the topic README's progress table when the directory is created, and complete it at the write-up.

## Git Workflow

1. Work on `master` and commit frequently with clear messages
2. When an experiment is written up, tag its final state and push the tag: `exp/NNNNN` (llm-fundamentals), `exp/vm-NNNNN`, `exp/ts-NNNNN`, `c/NNNNN`
3. A last commit marks the experiment complete with its source tag

## Large Files

Checkpoints, logs, videos and datasets stay out of the repo, in `~/data/research/<topic>/exp_NNNNN/`.

- Experiment READMEs quote the key numbers, not full logs
- Small PNGs for a README go in the experiment's `images/` folder (at most 960 px wide and 200 KB each)

---

*"It's not about pre-programming every detail – it's about designing systems that can learn to wire themselves."*
