# vm-00127: A Clock for an Input

**Date:** 2026-11-28
**Status:** Complete (one seed an arm: a look, not a measurement)
**Source:** `exp/vm-00127` (code: `visual-motor-agent/dev/`)
**Outputs:** `~/data/research/visual-motor-agent/exp_00127/`
**Task plan:** [`../tasks/00140-clock-input.md`](../tasks/00140-clock-input.md)

## Goal

The owner, 2026-11-28: "do the next one - same as current experiment but it's not black - each pixel get random delta value 0 to 1 which is constant and each tick this value is added to input initially black image and once it reaches to 1 or more (the value) - it resets to zero so each pixel grows in gray scale and then drops once overflown - do either 0 to 1 or 0 to 255 or what ever current imput image values are - and thus this tinitially random conctant delta value should match the scale so it it's 0-255 - each pixel's delta initialized with random value 0 to 255. and once you finish - do a replay and video and after that we will discuss additional experiments on how to replay it properly so we see the ball".

vm-00126 gave the model a black frame at every tick, and the real frame only as the target of its updates. Here the frame it is given is a clock: it says what tick it is and nothing of the world. What do the weights then hold of the life, and can it be played back?

## Method

**The clock** (`online.clock = 1`, new). Every pixel of the frame the model is given is a counter of its own:

- its step is a whole number from 0 to 255 grey levels, drawn once at the life's start and kept (`RUN/clock.npy`);
- at tick 1 the pixel is 0 (black); at every tick its step is added;
- when the value would be 256 or more it goes back to 0.

A pixel with step 1 climbs for 256 ticks, one with step 100 shows 0, 100, 200 and starts again, one with step 0 stays black. No two ticks of a life show the same frame. The targets and memory are the real frames. Every stored step keeps its tick (a new field of the memory), and a replayed step is given the clock as it was at its own tick. The body's values and the move stay as they are, as in vm-00126: in the court the body's hunger is the score (a hit sets it to 0, a miss adds .5), in the disc world it is 0.

**The lives.** The one watching transformer (`configs/W1_discs.json`, `configs/W1_breakout.json`), seed 1, 60k ticks: vm-00126's lives with the clock in place of black.

| Arm | World | The update |
|---|---|---|
| CB, CD | the court, the discs | as always: the newest window and 7 chunks replayed from memory |
| CB1, CD1 | the court, the discs | `online.batch = 1`: the newest window only (mine in vm-00126; kept so that the two experiments stand side by side) |

**In the life** (`online.pred_score`, as vm-00126): at every tick, before the model learns from the frame, its sharp picture of that frame. Here that is a tick whose clock it has never been given.

**The replay** (`pred_show.py replay`; the owner: "once you finish - do a replay and video"). The last weights, with learning off, are given the clock of the life's own ticks again, from tick 1 to tick 60,000 and for 2,000 ticks after the life's end, and paint each tick's frame. The world is made again from the life's seed (checked against the 727 frames each life kept), so every replayed picture stands beside the real frame of its tick.

- **How a tick's window is handed over.** *As the life acts* (sliding): the tick with the 7 ticks before it. *In memory's chunks:* the life cut into the chunks of 8 ticks that long-term memory holds (ticks 1 to 8, 9 to 16, ...), each tick read at its own step of its chunk: the very windows the updates replayed. *Each tick alone:* a window of one step, nothing before it.
- **The body's values:** the real ones, as the life gave them; for the court lives also held at their mean over the life, so that nothing of the world is given at all.
- **The picture:** sharp (`pair`), as always; for the lives with memory also as every pixel's expected value, which keeps what the sharp decoding rounds away.

**How a replay is read** (`pred_show.py replayed`).

- The error a pixel in grey levels (rms), beside the scenery's (every pixel's median over the life), the mean frame's and copy's (the last real frame).
- The things by `wm_measures`' reader: found (anywhere within 8 px), held (within 2 px of the true place).
- **A control:** every replayed picture is also read against the world 500 ticks later. A picture that holds a paddle at a usual place scores the same against both; one that shows its own tick scores better against its own.
- The picture's grey where a thing is (the paddle's grey is 200, the ball's 255, a disc's 94; the court's background 20, the discs' 21).

The lives ran two a card: at 31 ticks per second with memory in the updates (the RTX 4090, 32 minutes) and at 65 without (the RTX 3090, 15 minutes). To replay one life takes about two minutes.

## Readings, set before the results

One seed an arm: a look.

1. **Does the replay show the life?** The replayed pictures against the real frames, over the whole life: the error, the court's paddle, the ball; the discs.
2. **Recent ticks against old ones:** the replay by the tick's age.
3. **A tick never lived** (after the life's end, and in the life the tick about to be learnt): what does the model paint?
4. **Replay in the update against none:** CB, CD against CB1, CD1.

**What I expected** (written before any life of this experiment ran):

- With the usual update the replay shows more than the scenery: the court's paddle near its place for a good share of the ticks, recent ticks better than old ones. The model has 2.17M weights and each stored tick comes back some tens of times in the updates, which is not enough to keep 60k frames exactly.
- The ball is seldom replayed: 4 pixels at a place that has to be right to the pixel, and a ball not painted costs less than a ball painted a few pixels off. The owner expects as much ("how to replay it properly so we see the ball").
- The discs: at most blurred patches where the large discs were at recent ticks; mostly the background.
- A tick never lived shows the scenery, perhaps with the paddle of the last ticks.
- Without replay in the update (CB1, CD1) the replay shows only the last ticks: the weights hold the present, as in vm-00126, and the clock adds little.

**Added while building, before any life had run** (mine): the two ways to hand a window over (as the life acts, in memory's chunks), the body's values held at their mean, the control against the world 500 ticks later.

**Added after the first replays were seen** (mine): each tick alone; the picture as the expected value and the grey where a thing is; the reading by a tick's step in its chunk and by part of the life.

## Results

One seed an arm: every number below is one life's.

- **With the clock and memory in its updates, the life is in the weights.** Replayed in memory's chunks, the court life (CB) paints the paddle within 2 px of its true place at .726 of its 60,000 ticks (the same pictures against the world 500 ticks later: .107), and the painted paddle's place follows the real one's with a correlation of .94. The disc life (CD) paints the food discs: found near their places at .863 of the ticks, within 2 px at .390 (.007); the poison discs, smaller and chequered, at .076 (.023). The replayed picture is nearer to the real frame than the scenery is: 11.3 grey levels a pixel against 15.6 in the court (copy 10.2), 25.1 against 33.4 in the disc world (copy 16.8).
- **The ball is not replayed, and no decoding would show it.** A ball is painted in .002 of the pictures. As expected values the pictures hold 22.3 grey levels where the ball is, against 20.4 where it is 500 ticks later and 20.0 for the empty court; a ball is 255. The ball's place is next to absent from the weights.
- **A tick is recalled only inside the window it was stored in.** Given the clock as the life acts, CB holds the paddle at .179 of the ticks: at .719 of those that end a chunk, where the window is the chunk, and at .095 to .110 of the others, which is chance. Given each tick alone it holds the paddle only for the ticks that begin a chunk (.565; the others .103 to .131). In memory's chunks every step is recalled (.565 to .791). The discs are the same: as the life acts the food is held at .332 of the ticks that end a chunk and at none of the others.
- **Old ticks are replayed best.** The paddle is held at .808 of the life's first 5,000 ticks and at .468 of its last 5,000; the food discs at .572 and .068. A chunk of the first 5,000 ticks was drawn for an update about 178 times by the life's end, one of the last 5,000 about 2 times (arithmetic, not a count).
- **A tick never lived:** after the life's end the paddle of the first 8 ticks is near its place (.875: the present, still in the weights), and from 9 ticks on the replay is at chance (.036, .107, .122); the disc life paints discs that are not there (the food held at .003). In the life, the picture of the tick about to be learnt has a paddle in .864 of the kept pictures, a median of 7.0 px from the real one (vm-00126's black life with replay: a paddle in .005).
- **Without memory in the updates only the present is replayed.** CB1 holds the paddle at .875 of the life's last 8 ticks, at .268 of the 56 before them, and at chance further back (.100 over the life, the control .100). CD1 paints no disc at any tick.

![The court: the paddle and the ball held in the replay, over the life](images/held_court.png)

*The court. The share of the ticks at which the replayed picture has the thing within 2 px of its true place, by the tick of the life (24 parts of 2,500 ticks). Blue: the life with memory replayed in memory's chunks; orange: the same life given the clock as the life acts; green: the life without memory; dashed: the blue replay's pictures read against the world 500 ticks later.*

![The discs: the food and the poison held in the replay, over the life](images/held_discs.png)

*The same for the disc world.*

![The court replayed at a few ticks](images/replay_court.png)

*The court at a few ticks: the clock the model is given, the real frame, and the replayed pictures. Tick 10,000 ends a chunk: there the two ways to hand a window over are one.*

![The discs replayed at a few ticks](images/replay_discs.png)

*The same for the disc world.*

![The picture's error over the life](images/errors.png)

*In the life: the error of the model's picture of the tick about to be learnt (blue), beside the last real frame (copy, dashed) and the mean of all frames so far (dotted). By 1,000 ticks.*

### 1. Does the replay show the life?

Yes, where the things are large, if the windows are handed over as memory replayed them.

- **The court (CB, in memory's chunks).** A paddle is painted in .986 of the pictures, a median of 1.5 px from the real one; the reader finds the paddle within 2 px at .726 of the ticks, against .107 for the same pictures read against the world 500 ticks later. The picture's error is 11.3 grey levels a pixel: below the scenery's 15.6 and the mean frame's 14.2, above copy's 10.2. Read against the world 500 ticks later the pictures are worse than the scenery (18.7): they are pictures of their own ticks.
- **The ball.** A ball is painted in .002 of the pictures; the reader finds a ball within 2 px at .005 of the ticks, the control .003.
- **The discs (CD, in memory's chunks).** The food discs (radius 8 to 11 px, plain grey) are found near at .863 of the ticks and within 2 px at .390 (the control .007); where a food disc is, the picture's grey is 71.2 (a disc is 94, the background 21; where the disc is 500 ticks later: 31.6). The poison discs (radius 5 to 8 px, a chequer of the background) are found at .405 and within 2 px at .076 (.023). The picture's error is 25.1 against the scenery's 33.4, the mean frame's 29.8 and copy's 16.8.

### 2. Recent ticks against old ones

Old ticks are replayed best, the opposite of what I expected. Memory draws 7 chunks an update uniformly from all it holds, so a chunk stored early is drawn far more often by the life's end than one stored late: about 56 × ln(60,000 / its tick) times.

| Ticks of the life | A chunk there was drawn about | CB: the paddle held | CD: the food held | CD: the poison held | CB: the picture, rms | CD: the picture, rms |
|---|---|---|---|---|---|---|
| 1 to 5,000 | 178 times | .808 | .572 | .155 | 10.5 | 21.7 |
| 10,001 to 15,000 | 88 | .814 | .548 | .153 | 10.4 | 22.1 |
| 20,001 to 25,000 | 55 | .792 | .500 | .090 | 10.7 | 22.8 |
| 30,001 to 35,000 | 34 | .754 | .419 | .066 | 10.9 | 23.9 |
| 40,001 to 45,000 | 19 | .696 | .299 | .026 | 11.4 | 25.9 |
| 50,001 to 55,000 | 7 | .608 | .145 | .009 | 12.3 | 29.5 |
| 55,001 to 60,000 | 2 | .468 | .068 | .005 | 13.7 | 32.3 |

The column of draws is arithmetic, not a count from the lives; besides, every tick is in 8 newest windows. The paddle needs few repetitions (held at .468 after about 2 draws) and levels off near .8 from some 88 draws on (.814, then .808). The discs need many: the food is held at .068 of the last 5,000 ticks and is still rising at the top (.548 at about 88 draws, .572 at 178). Age and the number of draws go together in these lives, so this look cannot tell the two apart: that the draws are the cause is my reading.

The life's last ticks are a case of their own. Their chunks were hardly drawn at all, yet in the court the paddle is held at .625 of the ticks 9 to 64 back against .377 of those 65 to 512 back; as the life acts it is held at 1.000 of the last 8 ticks and .304 of the 56 before. That is the present, which the newest windows have just taught: the paddle has not gone far in 64 ticks.

### 3. A tick never lived

- **After the life's end** the clock goes on to frames the model was never given. In the court the first 8 ticks still have the paddle near its place (.875); from 9 ticks on a paddle is painted in most pictures (.922) at a place that is no better than chance (held .036, .107 and .122; the control .107, .062, .064), and the picture is worse than the scenery (17.9 against 15.6). The disc life paints discs that are not there: its picture after the end is worse than the empty background (37.2 against 33.4), the food found near at .158 and held at .003.
- **In the life, the tick about to be learnt.** Over the life after its first 1,000 ticks the picture's error is 15.8 (CB) and 33.9 (CD) against the mean frame's 14.3 and 29.8 and copy's 10.2 and 16.8: about the scenery, as in vm-00126 (15.6 and 33.4). But the court's picture now has a paddle in it: in .864 of CB's kept pictures, a median of 7.0 px from the real one (a paddle at its mean place: 13.6 px), where vm-00126's black life with replay painted a paddle in .005 of its pictures. With black frames a replayed window of long ago looked like the present one and replay wiped the present out; the clock tells them apart, and the newest ticks' paddle carries over to the next tick.

### 4. Replay in the update against none

Without memory in the updates the weights hold the present and nothing else, as in vm-00126.

- **CB1** (the court, the newest window only): the paddle of the life's last 8 ticks is held at .875, that of the 56 before at .268; over the life at .100, which is the control's .100. The painted paddle's place has nothing to do with the real one's (a correlation of −.00). The picture over the life is worse than the scenery (18.4 against 15.6): a paddle at the wrong place costs twice.
- **CD1** (the discs, the newest window only): the empty background at every tick (33.4, the scenery 33.4; the food found at .000).
- **In the life** the clock did not help CB1: a paddle in .410 of its kept pictures, 4.0 px from the real one, where vm-00126's black life without replay had .980 and 2.5 px. One seed each.

### 5. How the window is handed over (mine)

The two ways to hand a tick's window to the frozen model were set before the lives ran; that they would differ this much I did not foresee.

| The life's ticks by their step in their chunk of 8 | CB, the paddle held: in memory's chunks | As the life acts | Each tick alone | CD, the food held: in memory's chunks | As the life acts | Each tick alone |
|---|---|---|---|---|---|---|
| step 1 | .565 | .107 | .565 | .171 | .000 | .171 |
| step 2 | .674 | .095 | .104 | .331 | .000 | .000 |
| step 3 | .734 | .110 | .115 | .427 | .000 | .000 |
| step 4 | .771 | .095 | .110 | .480 | .000 | .000 |
| step 5 | .791 | .101 | .131 | .490 | .000 | .000 |
| step 6 | .788 | .097 | .103 | .473 | .000 | .000 |
| step 7 | .764 | .107 | .122 | .415 | .000 | .000 |
| step 8 | .719 | .719 | .121 | .332 | .332 | .000 |
| all | .726 | .179 | .171 | .390 | .042 | .021 |

- **As the life acts**, a tick's window is the tick and the 7 before it. For a tick that ends a chunk that window is the chunk, and the tick is recalled; for the other seven of eight the window begins in the chunk before, and nothing is recalled: the court's paddle is at chance, and the disc life paints the empty background.
- **Each tick alone** is recalled only where it begins a chunk, which is where the updates gave it with nothing before it.
- **So the address of a memory is the chunk's clock from its first tick on,** not the tick's own clock. The model was replayed every tick at one step of the window only, always after the same ticks, and it learnt to tell the frame from all of that together. Nothing in the updates asked for more.
- Within a chunk the first step is recalled worst (.565, .171) and the middle steps best (.791, .490). The middle is best because the painted things go only a part of their real way inside a chunk, so that they are short of their true place at its ends (the scratch count below). Why the first step is worse than the last besides, I have not tested: at the first step there is no earlier tick of the chunk to lean on.

For the replay this is the answer to "how to replay it properly": hand the windows over as memory holds them. For the model it is a limit: the life as it acts, tick by tick with the 7 ticks before, cannot reach these memories.

### 6. The ball

- **The sharp picture** has a ball in .002 of the replayed pictures.
- **As expected values** (`chunk+mean`) the pictures hold 22.3 grey levels at the ball's true place, 20.4 at the place it has 500 ticks later, and the empty court has 20.0. Of a ball's 255 that is under one part in a hundred above another tick's place. For the oldest ticks, drawn most often, it is 22.5 against 20.4. The paddle's place by the same reading: 148.6 against 56.8 (a paddle is 200).
- So the ball is not rounded away by the sharp decoding, as the serve was in vm-00124: its place is not in the weights. No other way of reading these weights will show it.
- **Why the paddle and the discs and not the ball** (my reading, not tested): the ball is 4 pixels of 4,096, the paddle 24, a food disc 200 to 380. Every pixel counts the same in the loss, so the ball's place is worth a sixth of the paddle's and a fiftieth or less of a food disc's. And it moves 1.5 px a tick in two directions, where the paddle moves a median of .81 px along one row.

### The body's values held at their mean

In the court the body's hunger is the score, which is of the world. With the body's values held at their mean over the life, so that the model is given nothing but the clock, CB replayed in memory's chunks holds the paddle at .527 of the ticks against .726 with the real values (the picture 13.3 against 11.3). So most of the replay comes from the clock alone, and a part does not. Whether the hunger tells something of the court, or a window with other body values is simply no longer the window that was stored, this does not say; the second would fit reading 5. As the life acts: .152 against .179.

### Do the replayed things move? (a scratch count, made after the write-up)

The owner asked: "can you say that it is memorizes movements depending on a clock and can replay it back?" The readings above say where a thing is at a tick. They do not say whether it moves inside a chunk of 8 ticks or stands still there, one picture a chunk. Two counts on the replay in memory's chunks say it (`moves127.py`, `moves127b.py` and their logs, kept beside the outputs in `scratch/`):

- **The way a thing goes inside a chunk.** The reader gives where a picture has a thing relative to its true place, so the painted way between two ticks is the real way plus the change of that shift. From the first to the last step of a chunk a food disc goes 10.5 px; the two painted food discs go 6.8 and 7.3 px along the same way, .65 and .69 of it (3,127 and 3,190 chunks: those where the disc is found at both steps and does not turn between them). The court's paddle, where it goes 2 px or more in a chunk (a mean of 6.0 px), goes 3.5 px in the pictures: .59 of the way (4,550 chunks). The count's own two checks: the real frames in place of the pictures give 1.00, and each chunk's 4th real frame held still for its 8 steps gives .00 to .01.
- **Which tick a picture is nearest to.** Over the pixels a food disc passes in its chunk, the picture of step 1, 2, ... 8 is nearest to the real frame of step 2, 3, 3, 4, 5, 6, 6, 7; over the paddle's two rows, to that of step 3, 4, 4, 5, 5, 6, 6, 7. The real frames give 1 to 8, a held frame step 4 at every step.
- **So yes: what is replayed is the movement,** in the right order and squeezed toward the chunk's middle: inside a chunk the things go about six to seven tenths of their real way, and each chunk is at its place in the life (reading 1).
- **It is a recording, not a rule of movement:** the pictures are of their own ticks (read against the world 500 ticks later they are at chance, reading 1), and at the clock of a tick never lived nothing is replayed (reading 3).

### Against what I expected

- **Right:** the replay with memory shows more than the scenery and the paddle near its place for a good share of the ticks; the ball is not replayed; a tick never lived shows the scenery with the paddle of the last ticks; without replay in the update only the last ticks are replayed.
- **Wrong:** recent ticks are not replayed better than old ones but worse, since old chunks were drawn far more often. And the discs: I had at most blurred patches at recent ticks; the food discs are painted as discs near their places at .863 of the ticks, the old ones best.
- **Not foreseen:** that the window decides. As the life acts, seven ticks of eight are not recalled at all.

### The numbers

`make table` prints every table: each of the three ways to hand the windows over, by ticks back and by a tick's step in its chunk, the expected values and the body's values held. Here: the lives' own pictures, every replay over the whole life, and the replay in memory's chunks of the two lives with memory by ticks back.

### In the life: the picture of a frame before the model learns from it

| Life | Ticks | The picture, rms | Copy, rms | The mean frame, rms | Skill against copy | Skill against the mean frame |
|---|---|---|---|---|---|---|
| CB | 1k | 21.9 | 10.2 | 14.2 | −3.65 | −1.40 |
| CB | 5k | 16.0 | 10.1 | 14.3 | −1.51 | −.25 |
| CB | 20k | 15.8 | 10.3 | 14.3 | −1.37 | −.24 |
| CB | 40k | 16.5 | 10.3 | 14.2 | −1.56 | −.34 |
| CB | 60k | 11.0 | 9.2 | 14.3 | −.43 | .41 |
| CB | all after 1k | 15.8 | 10.2 | 14.3 | −1.41 | −.23 |
| CB1 | 1k | 21.3 | 10.2 | 14.2 | −3.37 | −1.25 |
| CB1 | 5k | 15.3 | 10.1 | 14.3 | −1.30 | −.15 |
| CB1 | 20k | 16.0 | 10.3 | 14.3 | −1.42 | −.26 |
| CB1 | 40k | 15.7 | 10.3 | 14.2 | −1.33 | −.22 |
| CB1 | 60k | 9.3 | 9.2 | 14.3 | −.03 | .58 |
| CB1 | all after 1k | 15.6 | 10.2 | 14.3 | −1.34 | −.19 |
| CD | 1k | 36.4 | 16.8 | 29.8 | −3.69 | −.49 |
| CD | 5k | 34.0 | 16.8 | 29.8 | −3.10 | −.30 |
| CD | 20k | 33.8 | 16.7 | 29.8 | −3.09 | −.29 |
| CD | 40k | 33.8 | 16.8 | 29.8 | −3.07 | −.29 |
| CD | 60k | 33.8 | 16.7 | 29.8 | −3.10 | −.29 |
| CD | all after 1k | 33.9 | 16.8 | 29.8 | −3.07 | −.29 |
| CD1 | 1k | 35.7 | 16.8 | 29.8 | −3.53 | −.44 |
| CD1 | 5k | 33.4 | 16.8 | 29.8 | −2.97 | −.26 |
| CD1 | 20k | 33.4 | 16.7 | 29.8 | −2.98 | −.26 |
| CD1 | 40k | 33.4 | 16.8 | 29.8 | −2.98 | −.26 |
| CD1 | 60k | 33.4 | 16.7 | 29.8 | −3.00 | −.26 |
| CD1 | all after 1k | 33.4 | 16.8 | 29.8 | −2.95 | −.26 |

### The court: the paddle and the ball in the pictures kept from tick 1,000 on

| Life | Pictures | With a paddle | The paddle's place off, median px | Within 2 px | Within 6 px | A paddle standing at its mean place: off, median px | With a ball pixel |
|---|---|---|---|---|---|---|---|
| CB | 654 | .864 | 7.0 | .242 | .480 | 13.6 | .000 |
| CB1 | 654 | .410 | 4.0 | .362 | .627 | 13.6 | .002 |

### The whole life, every way of replaying it: the ball and the paddle

| Life | The windows handed over | The replayed picture, rms | The scenery, rms | The ball held | Against the world 500 ticks later | The paddle held | Against the world 500 ticks later |
|---|---|---|---|---|---|---|---|
| CB | in memory's chunks | 11.3 | 15.6 | .005 | .003 | .726 | .107 |
| CB | as the life acts | 17.7 | 15.6 | .003 | .003 | .179 | .101 |
| CB | each tick alone | 18.0 | 15.6 | .004 | .003 | .171 | .113 |
| CB | in memory's chunks, the body's values held | 13.3 | 15.6 | .005 | .003 | .527 | .105 |
| CB | as the life acts, the body's values held | 18.0 | 15.6 | .003 | .003 | .152 | .096 |
| CB | in memory's chunks, as expected values | 10.3 | 15.6 | .002 | .001 | .668 | .092 |
| CB1 | in memory's chunks | 18.4 | 15.6 | .003 | .003 | .100 | .100 |
| CB1 | as the life acts | 18.4 | 15.6 | .003 | .003 | .101 | .101 |
| CB1 | each tick alone | 18.6 | 15.6 | .003 | .003 | .097 | .096 |
| CB1 | in memory's chunks, the body's values held | 18.4 | 15.6 | .003 | .003 | .100 | .100 |
| CB1 | as the life acts, the body's values held | 18.4 | 15.6 | .003 | .003 | .102 | .102 |

### The whole life, every way of replaying it: the food and the poison

| Life | The windows handed over | The replayed picture, rms | The scenery, rms | The food held | Against the world 500 ticks later | The poison held | Against the world 500 ticks later |
|---|---|---|---|---|---|---|---|
| CD | in memory's chunks | 25.1 | 33.4 | .390 | .007 | .076 | .023 |
| CD | as the life acts | 32.5 | 33.4 | .042 | .001 | .009 | .003 |
| CD | each tick alone | 32.9 | 33.4 | .021 | .001 | .001 | .001 |
| CD | in memory's chunks, as expected values | 21.8 | 33.4 | .372 | .006 | .069 | .008 |
| CD1 | in memory's chunks | 33.4 | 33.4 | .000 | .000 | .000 | .000 |
| CD1 | as the life acts | 33.4 | 33.4 | .000 | .000 | .000 | .000 |
| CD1 | each tick alone | 33.4 | 33.4 | .000 | .000 | .000 | .000 |

### The life replayed out of its last weights (the chunks of 8 ticks as memory replays them)

| Life | Ticks | Frames | The replayed picture, rms | Against the world 500 ticks later, rms | The scenery, rms | The mean frame, rms | Copy, rms |
|---|---|---|---|---|---|---|---|
| CB | the whole life | 60,000 | 11.3 | 18.7 | 15.6 | 14.2 | 10.2 |
| CB | the last 8 ticks | 8 | 12.5 | 14.8 | 15.6 | 14.2 | 9.4 |
| CB | 9 to 64 back | 56 | 11.7 | 19.7 | 15.6 | 14.2 | 9.6 |
| CB | 65 to 512 back | 448 | 14.5 | 18.8 | 15.6 | 14.2 | 9.1 |
| CB | 513 to 4,096 back | 3,584 | 13.9 | 18.2 | 15.6 | 14.3 | 9.9 |
| CB | 4,097 to 32,768 back | 28,672 | 11.5 | 18.8 | 15.6 | 14.2 | 10.2 |
| CB | 32,769 back and more | 27,232 | 10.6 | 18.7 | 15.6 | 14.3 | 10.2 |
| CB | 1 to 8 after the end | 8 | 10.9 | 12.8 | 15.6 | 14.3 | 9.8 |
| CB | 9 to 64 after the end | 56 | 18.5 | 17.8 | 15.6 | 14.4 | 9.4 |
| CB | 65 to 512 after the end | 448 | 17.9 | 18.2 | 15.6 | 14.3 | 9.8 |
| CB | 513 to 2,000 after the end | 1,488 | 17.7 | 18.5 | 15.6 | 14.3 | 10.0 |
| CD | the whole life | 60,000 | 25.1 | 39.7 | 33.4 | 29.8 | 16.8 |
| CD | the last 8 ticks | 8 | 34.6 | 33.8 | 33.3 | 29.6 | 16.7 |
| CD | 9 to 64 back | 56 | 34.3 | 38.0 | 33.4 | 29.8 | 16.8 |
| CD | 65 to 512 back | 448 | 33.8 | 37.2 | 33.4 | 29.7 | 16.6 |
| CD | 513 to 4,096 back | 3,584 | 32.4 | 36.9 | 33.4 | 29.8 | 16.8 |
| CD | 4,097 to 32,768 back | 28,672 | 26.3 | 39.3 | 33.4 | 29.8 | 16.8 |
| CD | 32,769 back and more | 27,232 | 22.3 | 40.5 | 33.4 | 29.8 | 16.8 |
| CD | 1 to 8 after the end | 8 | 42.1 | 40.5 | 33.2 | 29.6 | 16.3 |
| CD | 9 to 64 after the end | 56 | 36.4 | 36.4 | 33.5 | 29.9 | 17.0 |
| CD | 65 to 512 after the end | 448 | 37.2 | 36.8 | 33.4 | 29.8 | 16.7 |
| CD | 513 to 2,000 after the end | 1,488 | 36.6 | 36.5 | 33.4 | 29.8 | 16.8 |

### The paddle in the replayed pictures (held: found within 2 px of its true place; the same pictures against the world 500 ticks later)

| Life | Ticks | There | Found anywhere near | Held | Held, against the world 500 ticks later | The picture's grey where it is | Where it is 500 ticks later | The scenery's grey there |
|---|---|---|---|---|---|---|---|---|
| CB | the whole life | 60,000 | .935 | .726 | .107 | 162.5 | 56.4 | 20.0 |
| CB | the last 8 ticks | 8 | .500 | .500 | .250 | 112.8 | 82.8 | 20.0 |
| CB | 9 to 64 back | 56 | .982 | .625 | .000 | 160.1 | 40.6 | 20.0 |
| CB | 65 to 512 back | 448 | .696 | .377 | .080 | 113.8 | 46.5 | 20.0 |
| CB | 513 to 4,096 back | 3,584 | .770 | .456 | .105 | 121.6 | 55.2 | 20.0 |
| CB | 4,097 to 32,768 back | 28,672 | .925 | .696 | .101 | 159.5 | 54.6 | 20.0 |
| CB | 32,769 back and more | 27,232 | .970 | .799 | .114 | 171.9 | 58.6 | 20.0 |
| CB | 1 to 8 after the end | 8 | .875 | .875 | .625 | 141.9 | 121.2 | 20.0 |
| CB | 9 to 64 after the end | 56 | .357 | .036 | .107 | 44.2 | 55.1 | 20.0 |
| CB | 65 to 512 after the end | 448 | .304 | .107 | .062 | 51.4 | 45.2 | 20.0 |
| CB | 513 to 2,000 after the end | 1,488 | .409 | .122 | .064 | 60.2 | 46.7 | 20.0 |

### The ball in the replayed pictures (held: found within 2 px of its true place; the same pictures against the world 500 ticks later)

| Life | Ticks | There | Found anywhere near | Held | Held, against the world 500 ticks later | The picture's grey where it is | Where it is 500 ticks later | The scenery's grey there |
|---|---|---|---|---|---|---|---|---|
| CB | the whole life | 58,512 | .063 | .005 | .003 | 20.3 | 20.2 | 20.0 |
| CB | the last 8 ticks | 8 | .375 | .000 | .000 | 20.0 | 20.0 | 20.0 |
| CB | 9 to 64 back | 56 | .000 | .000 | .000 | 20.0 | 20.0 | 20.0 |
| CB | 65 to 512 back | 448 | .092 | .000 | .000 | 20.0 | 20.0 | 20.0 |
| CB | 513 to 4,096 back | 3,518 | .061 | .002 | .002 | 20.1 | 20.1 | 20.0 |
| CB | 4,097 to 32,768 back | 27,938 | .064 | .005 | .003 | 20.4 | 20.2 | 20.0 |
| CB | 32,769 back and more | 26,544 | .061 | .005 | .003 | 20.3 | 20.2 | 20.0 |
| CB | 1 to 8 after the end | 8 | .000 | .000 | .000 | 20.0 | 20.0 | 20.0 |
| CB | 9 to 64 after the end | 56 | .000 | .000 | .000 | 20.0 | 20.0 | 20.0 |
| CB | 65 to 512 after the end | 448 | .031 | .000 | .000 | 20.0 | 20.0 | 20.0 |
| CB | 513 to 2,000 after the end | 1,460 | .025 | .000 | .000 | 20.0 | 20.0 | 20.0 |

### The food in the replayed pictures (held: found within 2 px of its true place; the same pictures against the world 500 ticks later)

| Life | Ticks | There | Found anywhere near | Held | Held, against the world 500 ticks later | The picture's grey where it is | Where it is 500 ticks later | The scenery's grey there |
|---|---|---|---|---|---|---|---|---|
| CD | the whole life | 120,000 | .863 | .390 | .007 | 71.2 | 31.6 | 21.0 |
| CD | the last 8 ticks | 16 | .125 | .000 | .000 | 27.4 | 28.0 | 21.0 |
| CD | 9 to 64 back | 112 | .589 | .045 | .000 | 40.3 | 28.9 | 21.0 |
| CD | 65 to 512 back | 896 | .404 | .029 | .002 | 37.0 | 26.0 | 21.0 |
| CD | 513 to 4,096 back | 7,168 | .415 | .063 | .004 | 40.0 | 26.2 | 21.0 |
| CD | 4,097 to 32,768 back | 57,344 | .833 | .299 | .007 | 67.5 | 30.8 | 21.0 |
| CD | 32,769 back and more | 54,464 | .961 | .535 | .007 | 79.8 | 33.3 | 21.0 |
| CD | 1 to 8 after the end | 16 | .125 | .000 | .000 | 22.9 | 26.9 | 21.0 |
| CD | 9 to 64 after the end | 112 | .116 | .000 | .000 | 25.1 | 24.1 | 21.0 |
| CD | 65 to 512 after the end | 896 | .158 | .003 | .001 | 25.3 | 26.8 | 21.0 |
| CD | 513 to 2,000 after the end | 2,976 | .152 | .002 | .002 | 25.9 | 25.7 | 21.0 |

### The poison in the replayed pictures (held: found within 2 px of its true place; the same pictures against the world 500 ticks later)

| Life | Ticks | There | Found anywhere near | Held | Held, against the world 500 ticks later | The picture's grey where it is | Where it is 500 ticks later | The scenery's grey there |
|---|---|---|---|---|---|---|---|---|
| CD | the whole life | 120,000 | .405 | .076 | .023 | 37.0 | 32.7 | 21.0 |
| CD | the last 8 ticks | 16 | .188 | .000 | .000 | 21.0 | 31.2 | 21.0 |
| CD | 9 to 64 back | 112 | .268 | .000 | .045 | 25.4 | 29.2 | 21.0 |
| CD | 65 to 512 back | 896 | .242 | .004 | .008 | 25.7 | 28.2 | 21.0 |
| CD | 513 to 4,096 back | 7,168 | .174 | .006 | .010 | 24.5 | 27.2 | 21.0 |
| CD | 4,097 to 32,768 back | 57,344 | .296 | .035 | .021 | 30.9 | 31.9 | 21.0 |
| CD | 32,769 back and more | 54,464 | .553 | .130 | .027 | 45.2 | 34.4 | 21.0 |
| CD | 1 to 8 after the end | 16 | .062 | .000 | .000 | 21.0 | 28.6 | 21.0 |
| CD | 9 to 64 after the end | 112 | .250 | .000 | .000 | 23.2 | 28.9 | 21.0 |
| CD | 65 to 512 after the end | 896 | .269 | .011 | .001 | 27.3 | 26.2 | 21.0 |
| CD | 513 to 2,000 after the end | 2,976 | .287 | .011 | .009 | 26.1 | 27.0 | 21.0 |

### The court: what is painted

| Life | Ticks | Pictures with a ball | Pictures with a ball where the world has none | Pictures with a paddle | The paddle's place off, median px | The painted paddle's place with the real one's, correlation | With the real one's 500 ticks later |
|---|---|---|---|---|---|---|---|
| CB | the whole life | .002 | .002 | .986 | 1.5 | .94 | −.01 |
| CB | the last 8 ticks | .000 | – | .875 | 2.0 | −.59 | −.89 |
| CB | 9 to 64 back | .000 | – | .982 | 2.0 | .62 | .62 |
| CB | 65 to 512 back | .000 | – | .935 | 3.5 | .23 | −.10 |
| CB | 513 to 4,096 back | .001 | .000 | .954 | 3.0 | .78 | .05 |
| CB | 4,097 to 32,768 back | .002 | .003 | .984 | 1.5 | .93 | −.03 |
| CB | 32,769 back and more | .002 | .001 | .993 | 1.5 | .97 | −.00 |
| CB | 1 to 8 after the end | .000 | – | .875 | 1.0 | .79 | .91 |
| CB | 9 to 64 after the end | .018 | – | .911 | 15.0 | .49 | .55 |
| CB | 65 to 512 after the end | .000 | – | .922 | 17.0 | .05 | .17 |
| CB | 513 to 2,000 after the end | .001 | .000 | .931 | 13.5 | .20 | .09 |

## Checks

- `tests/test_clock.py` (19): the clock counted tick by tick as the owner described it, against the formula; the steps drawn once for a seed; no two ticks show the same clock; memory keeps every step's tick; no pixel of a real frame reaches the model (one set of weights given the clock in two worlds paints the same pictures); every step of every window of an update is given the clock of its own tick, with the real frames as targets (a life with its updates watched); what the option is refused with; the replay of a life whose weights never changed paints what the life painted, at every tick; the ways to hand a window over agree where their windows are one; the world made again must be the life's; the readings on a replay made by hand.
- The whole dev suite: 2,200 passed, 34 skipped; `tests/test_clock.py` and `tests/test_never_sees.py`, which import the tool, again after its last change (30 passed).
- Every life's and every replay's files: 207 checks, 0 failed. Among them: each life's settings differ from vm-00126's black life in the clock for black and in nothing else; the world made again equals each life's 727 kept frames; a tick that ends its chunk has the same picture as the life acts and in chunks, and one that begins a chunk the same alone and in chunks (but for a pixel at a rounding edge).
- The first replays were made while the tool was still changing; every number here is from the replays made again on the final code (`make replay`).

## Next

For the discussion the owner announced ("how to replay it properly so we see the ball"). Nothing below is started.

1. **The window.** The replay is proper when the windows are memory's chunks. To make any window work, the life's own included, memory could replay windows that begin at any tick, not only at a chunk's first: every tick would then be learnt at every step of the window. That costs nothing to run.
2. **Can these weights hold the ball at all?** A short life learnt for long: say 2,000 ticks of the court, then updates from memory alone to the usual 60k. If the ball of 2,000 ticks is not replayed after some thousand repetitions of each chunk, repetition is not what is missing.
3. **A loss that weighs what moves.** Every pixel counts the same, and the ball is 4 of 4,096. A weight on the pixels that differ from the scenery (the older models had `ppo.pred_changed_weight`) would make the ball's place worth learning.
4. **The clock and the picture together.** Give the model its own last picture beside the clock, so that the ball's flight is predicted from tick to tick and the clock only has to hold what cannot be predicted (a serve, a bounce off the paddle).

My order would be 2, then 3: a yes or no on whether the ball can be stored, then the cheapest change that should store it.

**The owner's word on the next experiments (2026-11-28, after this report):** "in next experiments we should not use tick number and attempt to restore exact clock back - we should use the clock we have at the moment of execution." As I read it: memory keeps no tick, no clock of a past tick is made again, and whatever the model is run on, a stored chunk in an update included, is given the clock of the moment. Proposals 1 and 2 give a stored chunk the clock of its own tick, as this experiment's lives and its replay do: under that word they are out. 3 and 4 stand. Asked whether a life under that word is the next one, the owner answered with another: a life that only dreams, without a clock ([vm-00128](../00128-only-dreams/README.md)).

## Files

- `Makefile`: `runs`, `replay`, `table`, `images`, `film`.
- `images/held_court.png`, `images/held_discs.png`, `images/replay_court.png`, `images/replay_discs.png`, `images/errors.png` (`make images`).
- Two videos (not in the repository), `~/data/research/visual-motor-agent/exp_00127/videos/replay_court.mp4` and `replay_discs.mp4` (`make film`): four stretches of 160 ticks (the life's first ticks, its middle, its last ticks, and the ticks after its end): the clock the model is given, the world, the life with memory replayed in memory's chunks and as the life acts, and the life without memory.
- Two scratch counts made after the write-up (not in the repository: `~/data/research/visual-motor-agent/exp_00127/scratch/moves127.py`, `moves127b.py` and their logs): whether the replayed things move inside a chunk.
- New in `dev/`: `online.clock` (`online.py`: `clock_steps`, `clock_frames`, the memory field `tick`; `lifetime.py`); `pred_show.py replay`, `replayed`, `film`, `filmstrip`, `held`, and `after` for a clock life; `wm_measures.Pieces(lived=True)` refuses a clock life; `tests/test_clock.py`.
