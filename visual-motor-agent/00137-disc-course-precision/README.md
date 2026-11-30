# vm-00137: Where a Dreamed Disc Goes Wrong

**Date:** 2026-11-29
**Status:** Complete (existing weights, one seed, no new life: a look, not a measurement)
**Source:** `exp/vm-00137` (code: `visual-motor-agent/dev/`)
**Outputs:** `~/data/research/visual-motor-agent/exp_00137/`
**Task plan:** [`../tasks/00150-disc-course-precision.md`](../tasks/00150-disc-course-precision.md)

## Goal

Since vm-00120 no change has made the disc world's dream hold a new disc clearly longer. Self-forcing, a life of 200k ticks, frame codes, rounding and the picture error all leave a food disc held on the exam for about 5 dreamed ticks (3 to 7 by seed and run), where a ruler laid through the last two frames holds it for 10. *(Corrected 2026-11-29 after a review of vm-00138. This had read "since vm-00119" and "5 or 6 dreamed ticks": one transformer in place of four had lengthened it, vm-00120, and with dreamed steps seed 1 holds the food for 7, the only one of vm-00121's six seeds to gain.)*

The owner, 2026-11-29: "lets think - can you estimate what we need to do (concentrate our effort) in the first plast with our research to move forward?" My estimate was one thing, the precision of motion in the dream, in three steps. The owner: "yes please, that sounds good for #1 and #2 and queue #3 after it".

This experiment is steps 1 and 2. No life is run.

1. **A yardstick in pixels** for the disc world: how far behind and how far to the side a dreamed disc is, beside the share held within 2 px.
2. **A probe on existing weights:** is a disc's place and speed in the code at all, and where does the error enter: in what the model keeps of a frame, in its first dreamed tick from a real history, or while it feeds on its own dream?

Step 3, a loss on dreamed ticks in the code model, is task 00151 (vm-00138).

## In short

- **A dreamed disc is not lost, it is misplaced.** At dreamed tick 8 a food disc that flies straight is still in the dream in .935 to 1.000 of the cases, in every one of fifteen scored checkpoints, and within 2 px of its true place in .224 to .565. A ruler through the last two frames keeps it within 2 px in .986.
- **In pixels a tick the models are alike.** Every model's food disc is off its heading by .30 to .39 px a tick (13 to 22 degrees) and goes .78 to .94 of its true way. The ruler through two frames is off by .08 px a tick (3 degrees).
- **The code keeps the place; the predictor does not use it.** A disc painted back by the hand from the code of a real frame sits a median .025 to .029 px from its true place, as fine as the reader reads a real frame (.021). A ruler through two such repainted frames is off its heading by .04 to .06 px a tick. The same models' dreams are off by .34 to .37.
- **The error is there at the first dreamed tick and grows.** With a wholly real history the first dreamed food disc is already .24 to .49 px to the side. The eighth dreamed tick alone adds .55 to .80 px.
- **A longer history does not help.** Shown only the last 2 real frames, the models' dreams are off their heading by .31 to .45 px a tick; shown 8 or 32, by .28 to .39. A ruler through the same frames goes from .076 to .017.
- **New discs cost pace; the heading is the dream's own.** On their own discs the plain lives of 60k ticks are off their heading as on the exam (.27 to .37 against .30 to .39). A life of 200k ticks makes the heading finer on its own discs (.36 to .22 and .35 to .20 in the two lives) and not on new ones (.37 to .38, .33 to .33).
- **The yardstick: the pixel numbers say where the error is, but they are not quieter than the share held** (I had expected them to be). Two runs of one life differ by up to .058 of the heading's error, where the lives lie between .30 and .39. The quietest number is the first dreamed tick's.
- **Training on its own dreamed steps is the one thing here that moves the exam's course** (vm-00121's self-forcing on patches, seed 1, two runs: the food's heading off by .30 and .33 against .39 and .37, held on its course at tick 8 in .56 and .47 against .34 and .34).

## What was built

**A finer reader (`wm_measures.locate_fine`, `read_fine`; the disc world only).** The reader of task 00132 places a thing to the whole pixel. The finer one starts there and draws the disc as the world draws it (a pixel is the disc's if its centre lies within the radius) at centres a fraction of a pixel away: within 1 px in steps of .25, then within .25 px of the best in steps of .05, then within .05 in steps of .01. The place is where the reader's gain is largest, the middle of those places if several are equal. It uses the frame, the disc's radius and its paint, and nothing of a model.

On real frames it reads a food disc's own place to .032 px (root mean square; median .021) and a poison disc's to .089 (.057): a poison disc shows the view's checker, so half of its pixels say nothing. Read from the next real frame, a food disc's step of 1.5 px is found to .03 to .04 px, where the reader in whole pixels is .5 px off (`tests/test_drift.py`).

**A new part of the measures, `drift` (`wm_measures.py score --parts drift`).** It needs a model's dream and nothing else. On the exam's 256 regular starts it takes every thing that keeps the course of the last two real frames (no turn, no push, not standing; as the course part of vm-00121) and reads the dreamed thing's shift from the true one at dreamed ticks 1 to 16 with the finer reader. From the shifts, per kind of thing:

- by dreamed tick: found, held within 2 px, the median distance, the px behind, the px to the side, and what that one tick added;
- **the steady error of the first 8 dreamed ticks**, in px a tick: the straight line through a thing's 8 shifts, starting from no shift at the last real frame. Along the course it is an error of speed (and with the true speed, the share of the true way gone). Across the course it is an error of heading (the root mean square over the things; also as an angle);
- what is left around that line (jitter and the reader's own noise), and whether the sideways error of ticks 1 to 4 is kept in ticks 5 to 8 (a correlation over the things: 1 is one wrong heading kept, 0 a new error every tick);
- **the first dreamed tick alone:** the dream of one tick from a history that is wholly real;
- **the floors in the same numbers:** the rulers through the last 2 and 4 frames as seen (a disc's place read as the centroid of its pixels, vm-00119) and the last real frame held still.

**The same after a short warm-up (`--parts driftwarm`).** The model is shown only the last 2, 3, 4, 8 or 32 real ticks and dreams 8. Only the things with a straight past count (their course kept through the 8 real ticks before the dream), so that every history shows the same straight flight. Beside each stands the ruler through the first and the last of those frames.

**What the code keeps (`latent_wm.py place RUN`; the code model only).** The exam's real frames of the last 4 ticks before every start go through the eye and are painted back by the hand. The finer reader places every disc in the repainted frames, and a ruler is laid through the disc as repainted in the last 2 frames, and in the last 4. This is a lower bound on what the code holds: what the hand shows of it. The universal model's patch tokens are the frame itself (each pixel's grey level, exact), so for it the question does not arise.

**Reading tools.** `wm_measures.py drift FOLDER[@STEP][:LABEL] ...` prints the tables, a column a life; `--set home64` the lives' own world; `--pairs A B ...` two runs of one life side by side; `-o PNG` the picture of the drift by dreamed tick, `-o PNG --warm` the heading's error by the real ticks shown.

## What was scored

Existing weights of the disc world, seed 1, the dream with `pair` (the token model) and `mode` (the codes). All on the RTX 4090. Two sets: the exam's working set (16 worlds whose discs and dots are new to every life; 256 starts) and, added after a first look at the results (below), each life's own world after its end (64 starts).

| Name here | Life | What it is |
|---|---|---|
| patches | OD of vm-00120, 60k | one transformer on patches (the universal model, watching) |
| patches, 200k | OD of vm-00122 at 200k (at 60k it is the second run of "patches") | the same seed, a longer life |
| patches, dreamed steps | SD3 of vm-00121, 60k (run again in vm-00122, there to 200k) | up to 3 of its own dreamed steps in 2 of 7 replayed windows |
| codes | AD16 of vm-00134 (run again in vm-00136: YAD16) | a CNN's frame code, a transformer on the codes, 16 tokens a frame |
| codes, no picture error | QD0 of vm-00135 | the same without the painted frame in the predictor's loss |
| rounded | QD8 of vm-00135 (run again: YQD8) | the code rounded to 8 levels |
| rounded, picture error | XD8 of vm-00136 (run again: YXD8) | with the picture error of the expected code |
| rounded, picked | XD8h of vm-00136 (run again: YXD8h) | with the picture error of the picked code |

Fifteen checkpoints in all. A code life takes about a minute to score, a life on patches about three.

## Results

### 1. A dreamed disc is not lost: it is in the wrong place

| At dreamed tick 8, a disc on its course (the exam; food 294, poison 342) | patches | patches, 200k | patches, dreamed steps | codes | codes, no picture error | rounded | rounded, picture error | rounded, picked | a ruler through the last 2 frames |
|---|---|---|---|---|---|---|---|---|---|
| The food: still in the dream | .997 | .997 | 1.000 | .952 | .959 | .973 | .986 | .935 | – |
| The food: held within 2 px | .344 | .422 | .565 | .364 | .224 | .354 | .378 | .401 | .986 |
| The food: median distance, px | 2.77 | 2.41 | 1.78 | 2.53 | 3.30 | 2.65 | 2.43 | 2.32 | 0.73 |
| The food: px behind | 1.66 | 1.36 | 0.98 | 1.61 | 2.87 | 1.80 | 1.66 | 1.36 | 0.01 |
| The food: px to the side | 2.64 | 2.53 | 1.97 | 2.46 | 2.58 | 2.42 | 2.42 | 2.34 | 0.48 |
| The poison: still in the dream | 1.000 | 1.000 | 1.000 | .947 | .854 | .962 | .997 | .985 | – |
| The poison: held within 2 px | .377 | .468 | .427 | .465 | .178 | .392 | .412 | .442 | .950 |
| The poison: median distance, px | 2.74 | 2.11 | 2.22 | 2.02 | 3.39 | 2.37 | 2.23 | 2.17 | 0.82 |
| The poison: px behind | 2.04 | 1.12 | 1.56 | 1.12 | 2.53 | 1.71 | 1.71 | 1.48 | 0.00 |
| The poison: px to the side | 1.97 | 1.82 | 1.96 | 1.77 | 1.77 | 1.74 | 1.71 | 1.51 | 0.58 |

- **The disc is there.** A food disc on its course is found at tick 8 in .935 to 1.000 of the dreams (all fifteen checkpoints), a poison disc in .947 to 1.000 (codes without the picture error: .854).
- **It is behind and, more, to the side.** The food is 1.0 to 1.8 px behind (without the picture error 2.9) and 2.0 to 2.6 px to the side; the ruler .01 and .48.
- **So the share held is low for every model:** .22 to .56 of the food, .18 to .47 of the poison (the life of 200k with dreamed steps, not in the table: .66), where the ruler through two frames holds .986 and .950 of the discs that fly straight.

![How far behind and to the side a dreamed disc is, by dreamed tick](images/drift.png)

*A disc on its course on the exam: px behind (left) and px to the side (right) by dreamed tick, the food above, the poison below. Six lives and the ruler through the last two frames. The line at 2 px is where "held" ends: to the side, the food crosses it at tick 7 to 9 and the poison at tick 9 or 10.*

### 2. In pixels a tick: the pace and the heading

| The steady error of the first 8 dreamed ticks (the exam) | patches | patches, 200k | patches, dreamed steps | codes | codes, no picture error | rounded | rounded, picture error | rounded, picked | a ruler through the last 2 frames |
|---|---|---|---|---|---|---|---|---|---|
| The food: share of the true way gone | .872 | .890 | .925 | .879 | .781 | .861 | .870 | .894 | .999 |
| The food: too slow by, px a tick | .192 | .165 | .113 | .181 | .329 | .208 | .195 | .159 | .001 |
| The food: off its heading by, px a tick (rms) | .391 | .381 | .297 | .354 | .367 | .349 | .355 | .339 | .078 |
| The food: off its heading by, degrees (rms) | 18.6 | 18.3 | 12.9 | 18.0 | 21.7 | 17.4 | 17.2 | 15.9 | 3.0 |
| The food: sideways error of ticks 1 to 4 kept in ticks 5 to 8 (correlation) | 0.61 | 0.64 | 0.68 | 0.73 | 0.70 | 0.71 | 0.74 | 0.72 | 0.99 |
| The food: left around the straight line, px (rms) | 0.68 | 0.64 | 0.45 | 0.56 | 0.64 | 0.56 | 0.50 | 0.51 | 0.03 |
| The poison: share of the true way gone | .687 | .829 | .759 | .819 | .586 | .725 | .729 | .773 | 1.001 |
| The poison: too slow by, px a tick | .235 | .128 | .181 | .135 | .311 | .206 | .203 | .170 | −.001 |
| The poison: off its heading by, px a tick (rms) | .292 | .274 | .288 | .251 | .249 | .262 | .243 | .232 | .098 |
| The poison: off its heading by, degrees (rms) | 41.7 | 31.2 | 33.7 | 28.2 | 36.8 | 33.5 | 33.6 | 26.9 | 7.5 |
| The poison: sideways error of ticks 1 to 4 kept in ticks 5 to 8 (correlation) | 0.44 | 0.47 | 0.56 | 0.37 | 0.49 | 0.42 | 0.41 | 0.56 | 0.99 |
| The poison: left around the straight line, px (rms) | 0.74 | 0.73 | 0.58 | 0.81 | 0.89 | 0.66 | 0.57 | 0.50 | 0.04 |

- **The heading.** Every model's food disc is off by .30 to .39 px a tick, 13 to 22 degrees; the ruler through two frames by .078 px a tick, 3 degrees. The poison: .23 to .29 px a tick against .098. In degrees the slow poison disc is worse off (27 to 42), since the same sideways error turns a slower thing further.
- **The pace.** The food goes .78 to .92 of its true way, the poison .59 to .83.
- **A wrong heading is mostly kept.** The food's sideways error of ticks 1 to 4 and that of ticks 5 to 8 correlate at .61 to .74: a dreamed disc leaves on a wrong course and stays on it. For the poison .37 to .56, and more is left around the straight line (its reading is coarser, and it moves half as far).
- **What moves these numbers and what does not.** Codes against patches, rounding, the picture error of a rounded code, and 200k ticks of life leave the food's heading between .34 and .39. Without the picture error the code's pace falls (.78; vm-00135's control). With dreamed steps in training the heading is .297 and the pace .925 (its second run: .329 and .913).

### 3. Where the error enters

Three numbers in px a tick, side by side: what the code keeps of the speed, what the predictor makes of a real history, and what the dream does to it.

| What the code keeps of a disc (the exam's real frames through the eye and back through the hand) | codes | codes, no picture error | rounded | rounded, picture error | rounded, picked | the real frames themselves |
|---|---|---|---|---|---|---|
| The food as repainted: from its true place, px (median) | .025 | .026 | .028 | .028 | .029 | .021 |
| The food as repainted: from its true place, px (rms) | .043 | .044 | .056 | .054 | .056 | .032 |
| The food: a ruler through 2 repainted frames, off its heading by, px a tick (rms) | .042 | .047 | .061 | .056 | .063 | .037 |
| The food: that ruler holds it within 2 px at tick 8 | 1.000 | 1.000 | .986 | .990 | .983 | 1.000 |
| The food: a ruler through 4 repainted frames, px a tick (rms; a straight past) | .019 | .021 | .025 | .026 | .025 | .017 |
| The food: the same model's dream, off its heading by, px a tick (rms) | .354 | .367 | .349 | .355 | .339 | – |
| The poison as repainted: from its true place, px (median) | .065 | .066 | .070 | .069 | .068 | .057 |
| The poison as repainted: from its true place, px (rms) | .107 | .112 | .120 | .120 | .118 | .089 |
| The poison: a ruler through 2 repainted frames, off its heading by, px a tick (rms) | .112 | .112 | .127 | .123 | .126 | .092 |
| The poison: that ruler holds it within 2 px at tick 8 | .886 | .886 | .851 | .865 | .857 | .936 |
| The poison: a ruler through 4 repainted frames, px a tick (rms; a straight past) | .040 | .040 | .048 | .046 | .045 | .033 |
| The poison: the same model's dream, off its heading by, px a tick (rms) | .251 | .249 | .262 | .243 | .232 | – |

- **The eye does not lose the place.** The food disc as repainted is a median .025 to .029 px from its true place (the real frames themselves: .021), the poison .065 to .070 (.057). Rounding to 8 levels costs a few thousandths.
- **Nor the speed.** A ruler through two repainted frames is off its heading by .042 to .063 px a tick for the food and keeps .983 to 1.000 of the food discs that fly straight within 2 px at tick 8. Over all the discs, turns included, it holds a food disc in most stretches for 11 or 12 ticks; the models' dreams hold it for 5 or 6. Through four repainted frames with a straight past: .019 to .026 px a tick.
- **The same models' dreams are off by .34 to .37 px a tick**, five to eight times the ruler through their own repainted frames.

| The first dreamed tick, and what a later one adds (the exam) | patches | patches, 200k | patches, dreamed steps | codes | codes, no picture error | rounded | rounded, picture error | rounded, picked | a ruler through the last 2 frames |
|---|---|---|---|---|---|---|---|---|---|
| The food: behind at the first dreamed tick, px | .176 | .162 | .096 | .163 | .246 | .195 | .168 | .133 | −.001 |
| The food: to the side at the first dreamed tick, px (rms) | .426 | .488 | .257 | .257 | .244 | .314 | .320 | .291 | .113 |
| The food: what dreamed tick 2 adds to the side, px (rms) | .453 | .490 | .326 | .361 | .348 | .362 | .397 | .371 | .070 |
| The food: what dreamed tick 4 adds to the side, px (rms) | .599 | .606 | .432 | .502 | .522 | .503 | .497 | .503 | .070 |
| The food: what dreamed tick 8 adds to the side, px (rms) | .774 | .703 | .549 | .688 | .733 | .599 | .649 | .803 | .071 |
| The poison: behind at the first dreamed tick, px | .159 | .110 | .144 | .190 | .342 | .180 | .186 | .118 | .000 |
| The poison: to the side at the first dreamed tick, px (rms) | .366 | .403 | .308 | .259 | .246 | .331 | .326 | .344 | .139 |
| The poison: what dreamed tick 2 adds to the side, px (rms) | .441 | .394 | .345 | .327 | .328 | .381 | .369 | .392 | .088 |
| The poison: what dreamed tick 4 adds to the side, px (rms) | .585 | .522 | .473 | .474 | .455 | .459 | .406 | .445 | .088 |
| The poison: what dreamed tick 8 adds to the side, px (rms) | .877 | 1.090 | .812 | 1.045 | .737 | .561 | 1.010 | .495 | .089 |

- **The first dreamed tick is already off.** Everything the model was given is real, and the food disc it paints for the next tick is .24 to .26 px to the side with the unrounded code, .29 to .32 with the rounded one and .43 to .49 on patches (with dreamed steps in training .26), and .10 to .25 px behind. The ruler through two frames as seen is off by .113 at its first tick, which is mostly its reading of where the disc is now; a ruler through the two last frames as the code keeps them is off by .06 to .09.
- **Then every tick adds more than the one before.** The second tick adds .33 to .49 px to the side (root mean square), the fourth .43 to .61, the eighth .55 to .80. The dream gets worse as it feeds on itself.

So the error enters twice. From a real history the predictor places the next disc three to eight times further off than a ruler through the same two frames as its own code keeps them, and in the dream that error grows.

### 4. A longer history does not make the heading finer

| Off its heading by, px a tick, by the real ticks shown before the dream (the exam; a straight past: food 168, poison 238) | patches | patches, 200k | patches, dreamed steps | codes | codes, no picture error | rounded | rounded, picture error | rounded, picked | a ruler through those frames |
|---|---|---|---|---|---|---|---|---|---|
| The food, shown 2 real ticks | .451 | .427 | .366 | .310 | .327 | .351 | .362 | .353 | .076 |
| The food, shown 3 real ticks | .395 | .382 | .320 | .291 | .327 | .340 | .341 | .320 | .046 |
| The food, shown 4 real ticks | .394 | .368 | .304 | .289 | .326 | .337 | .345 | .309 | .029 |
| The food, shown 8 real ticks | .390 | .374 | .276 | .294 | .328 | .322 | .327 | .298 | .017 |
| The food, shown 32 real ticks | .390 | .374 | .276 | .308 | .352 | .328 | .348 | .316 | – |
| The poison, shown 2 real ticks | .326 | .335 | .312 | .322 | .272 | .299 | .298 | .299 | .099 |
| The poison, shown 3 real ticks | .293 | .284 | .289 | .275 | .266 | .261 | .271 | .264 | .051 |
| The poison, shown 4 real ticks | .285 | .276 | .271 | .261 | .259 | .242 | .255 | .242 | .037 |
| The poison, shown 8 real ticks | .289 | .261 | .280 | .247 | .247 | .242 | .250 | .222 | .022 |
| The poison, shown 32 real ticks | .289 | .261 | .280 | .252 | .240 | .246 | .243 | .228 | – |

![The heading's error by the real ticks shown](images/history.png)

*The dream's error of heading by the number of real ticks the model was shown (a logarithmic scale), for the discs with a straight past. The models stay where they are; the ruler through those frames falls from .08 to .02 px a tick.*

- **The models take what they take from the last 2 or 3 frames.** With 2 real frames the food's heading is off by .31 to .45 px a tick; with 3, .29 to .39; with 8 or 32, .28 to .39. The poison gains a little up to 4 frames (.27 to .34, then .24 to .28).
- **A ruler gains a factor of four and a half:** .076 (2 frames), .046, .029, .017 (8 frames).
- The code model has a window of 32 frames and the model on patches one of 8; neither uses it for the course. vm-00119 found half of the window unused for the next frame; for the heading it is more than half.

### 5. New discs, or the dream itself?

On the exam every disc is new to the life. A first look at the exam's numbers showed a split by size: the life's own two food discs have radii of 9.5 and 10.9 px, and on the exam the food discs of 9.5 to 11 px go .91 to .97 of their true way, the smaller ones .83 to .91 (six lives; `scratch/heading137.py`, a scratch count). So I scored every life on its own world as well (64 starts after the life's end; 46 food discs and 80 poison discs on their course at tick 8, a small set).

| Life (seed 1) | food: off its heading, px a tick, the exam | its own world | food: share of the way gone, the exam | its own world | poison: off its heading, the exam | its own world | poison: share of the way gone, the exam | its own world |
|---|---|---|---|---|---|---|---|---|
| patches (vm-00120) | .391 | .337 | .872 | .928 | .292 | .267 | .687 | .704 |
| patches, the life of 200k at 60k | .370 | .365 | .865 | .905 | .284 | .245 | .714 | .697 |
| the same life at 200k | .381 | .216 | .890 | .969 | .274 | .210 | .829 | .923 |
| patches, dreamed steps (vm-00121) | .297 | .203 | .925 | .962 | .288 | .223 | .759 | .825 |
| patches, dreamed steps, the life of 200k at 60k | .329 | .351 | .913 | .922 | .256 | .205 | .817 | .878 |
| the same life at 200k | .333 | .196 | .939 | .990 | .234 | .180 | .894 | .966 |
| codes | .354 | .366 | .879 | .897 | .251 | .280 | .819 | .825 |
| codes, run again | .321 | .354 | .877 | .927 | .244 | .265 | .798 | .791 |
| rounded | .349 | .331 | .861 | .892 | .262 | .232 | .725 | .726 |
| rounded, run again | .298 | .278 | .890 | .939 | .247 | .209 | .704 | .739 |
| rounded, picked | .339 | .270 | .894 | .909 | .232 | .219 | .773 | .826 |
| rounded, picked, run again | .320 | .301 | .862 | .925 | .226 | .282 | .751 | .772 |
| a ruler through the last 2 frames | .078 | .071 | .999 | .993 | .098 | .084 | 1.001 | 1.005 |

- **The plain lives of 60k ticks are off their heading on their own discs as on new ones:** the food .27 to .37 px a tick at home against .30 to .39 on the exam. The pace is a little better at home (.89 to .94 against .86 to .89).
- **A longer life makes the heading finer at home only.** The two lives of vm-00122, each at 60k and at 200k: at home the food's heading goes from .365 to .216 and from .351 to .196, the pace from .905 to .969 and from .922 to .990. On the exam: .370 to .381 and .329 to .333.
- So the dream's course can be learnt much more finely than a life of 60k ticks learns it (to .20 px a tick; the ruler .07), and what a long life learns of it stays with the four discs it lived with.
- **A disc with another one close to it is slow.** On the exam a poison disc with another disc within 2 px goes .52 to .75 of its way, one with nothing within 10 px .77 to .90 (six lives, the same scratch count): the model hedges on the coming bounce. No pull of the heading toward the grid's axes was found (correlations between −.13 and .07).

### 6. The yardstick: how far two runs of one life differ

Six lives were run twice with the same seed (vm-00122, vm-00136). On the exam:

| Number (the exam; six lives run twice: patches, patches with dreamed steps, codes, rounded, rounded with the picture error, rounded picked) | Two runs differ by, at most | On average | The twelve lives lie between | The ruler through 2 frames | The lives' range over the largest difference |
|---|---|---|---|---|---|
| The food held within 2 px at dreamed tick 8 | .119 | .066 | .344 to .565 | .986 | 1.9 |
| The food: median distance at tick 8, px | 0.55 | 0.29 | 1.78 to 2.77 | 0.73 | 1.8 |
| The food: px behind at tick 8 | 0.41 | 0.23 | 0.98 to 1.80 | 0.01 | 2.0 |
| The food: px to the side at tick 8 | 0.46 | 0.31 | 1.96 to 2.64 | 0.48 | 1.5 |
| The food: too slow by, px a tick | .049 | .025 | .113 to .208 | .001 | 1.9 |
| The food: share of the true way gone | .033 | .017 | .861 to .925 | .999 | 1.9 |
| The food: off its heading by, px a tick (rms) | .058 | .036 | .297 to .391 | .078 | 1.6 |
| The food: off its heading by, degrees (rms) | 3.3 | 2.0 | 12.9 to 18.6 | 3.0 | 1.7 |
| The food: to the side at the first dreamed tick, px (rms) | .043 | .018 | .235 to .426 | .113 | 4.4 |
| The poison held within 2 px at dreamed tick 8 | .082 | .032 | .357 to .509 | .950 | 1.9 |
| The poison: median distance at tick 8, px | 0.29 | 0.11 | 1.93 to 2.74 | 0.82 | 2.8 |
| The poison: px behind at tick 8 | 0.39 | 0.16 | 1.12 to 2.04 | 0.00 | 2.4 |
| The poison: px to the side at tick 8 | 0.21 | 0.09 | 1.51 to 1.97 | 0.58 | 2.2 |
| The poison: too slow by, px a tick | .044 | .020 | .135 to .235 | −.001 | 2.3 |
| The poison: share of the true way gone | .058 | .027 | .687 to .819 | 1.001 | 2.3 |
| The poison: off its heading by, px a tick (rms) | .032 | .014 | .226 to .292 | .098 | 2.1 |
| The poison: off its heading by, degrees (rms) | 7.4 | 4.2 | 26.9 to 41.7 | 7.5 | 2.0 |
| The poison: to the side at the first dreamed tick, px (rms) | .026 | .013 | .259 to .366 | .139 | 4.1 |

- **The pixel numbers are not quieter than the share held.** Two runs differ by up to .058 of the food's heading error, where the twelve lives lie between .297 and .391: the lives' whole range is 1.6 times the largest difference. For the share held on its course the range is 1.9 times the largest difference (.119).
- **The first dreamed tick repeats best:** two runs differ by at most .043 px (food) and .026 (poison), the lives' range being four times that.
- **About half of a difference is the exam's size.** Drawing the exam's discs again with replacement moves one run's heading error by .013 to .017 px a tick (one standard deviation), which alone would make two runs differ by about .02; they differ by .018 to .058 (`scratch/noise137.py`, a scratch count). An exam four times as long would halve that part.
- **On the lives' own world the set is too small for one number a life:** two runs differ by up to .149 of the food's heading error (46 discs).
- **What the yardstick can tell.** The ruler through two frames is 3.8 of the largest differences away from the best life in the heading (.078 against .297) and 3.5 in the share held (.986 against .565). A change that takes a model a third of the way to the ruler will show in two runs; the differences among the lives scored so far, vm-00121's dreamed steps apart, will not.

## What it says about the next step

- **The code holds what is needed.** Nothing has to change in the eye or the hand: the loss on dreamed ticks can go to the predictor alone.
- **One-step training does not ask for the precision.** The predictor reads the speed from real frames at a fraction of the precision they hold, and no longer history helps: more frames, a longer window or a state would not be used as things stand.
- **The dream makes its own error worse,** and the one thing that moved the exam's course in this table is training on dreamed steps. Step 3 puts the loss on dreamed ticks 2 to 8 with the gradient passed back through the dream, so that an error of the first tick is seen eight ticks later, where it is eight times as large.
- **What step 3 is judged by** (set here, before it is run): the steady error of the food's heading and its pace, and the first dreamed tick, on the exam and on the life's own world, two runs. A gain is a heading error under .26 px a tick on the exam in both runs (the better of the two runs of "codes" less the largest difference between two runs, .321 − .058).
- **If the heading gets finer at home and not on the exam,** as in the long lives, the next thing is variety in the watched world (discs and dots replaced now and then), which has been proposed since vm-00121 and not run.

## My expectations (written in the task plan before anything was scored)

- **Right:** the code keeps the place, and more finely than I had expected (.025 px, not .1). The first dreamed tick is already off by more than .2 px. The food's wrong heading is kept (.61 to .74). A longer history does not help; I had said "not beyond 4 frames", and it is not beyond 2 or 3.
- **Wrong:** the pixel numbers are not a quieter yardstick than the share held. On both, two runs of one life differ at most by about a fifth of the way from the lives to the ruler.
- **Partly:** the finer reader reads a real food disc within .05 px (.032), a poison disc not (.089).
- **Not foreseen:** that the exam's slow pace is partly the new discs' sizes, and that a long life learns a finer heading for its own discs only.

## Limits

- One seed, existing weights. Two runs of one life differ by up to .058 of the heading error and .119 of the share held; no difference between two lives here is to be read finer than that.
- Only the things that keep their course are read (294 food and 342 poison discs at tick 8 on the exam). What a dream does at a turn is not in these numbers, and neither ruler knows a bounce.
- The finer reader is checked on real frames and on frames painted back from real ones. How finely it places a dreamed disc that has lost its shape is not known; what is left around the straight line (.45 to .68 px for the food) holds that noise and the dream's own wandering together.
- "What the code keeps" is read through the hand. It is a lower bound, and here the bound is already at the reader's own precision.
- The lives' own world: 64 starts, 46 food discs on their course at tick 8.
- The dreams were made on the RTX 4090; a rounded code's dream of a stretch differs with the card (vm-00136).

## Reproduction

```bash
cd visual-motor-agent/00137-disc-course-precision
make score CARD=1        # the drift part and its warm-ups on the exam, every life (about 25 minutes)
make score-home CARD=1   # the same on the lives' own world
make place CARD=1        # what the code keeps
make table               # the tables above; SET=home64: the lives' own world; table-twice: two runs of one life
make images
make test                # tests/test_drift.py (7), tests/test_latent_wm.py (23)
```

The whole dev suite with this experiment's code: 2,278 passed, 34 skipped. The numbers this report quotes were counted again from the scored files (`exp_00137/scratch/check137.py`: 67 checks, none failed).

Scratch counts (not reproduced by the Makefile): `exp_00137/scratch/heading137.py` (the pace by disc size and by the gap to the nearest disc), `noise137.py` (the exam's size in the difference between two runs), `gen137.py` (these tables from the scored files).

## Files

- `dev/wm_measures.py`: `locate_fine`, `read_fine`, `on_course`, `ruler_shift`, `seen_places`, `drift_stats`, `drift_part`, `drift_warm_part`, `drift_tables`, `drift_figure`, `drift_warm_figure`; `score --parts drift driftwarm`; `Exam.things` gives a disc's radius.
- `dev/latent_wm.py`: `place`.
- `dev/tests/test_drift.py` (7), `dev/tests/test_latent_wm.py` (23).
