# V488 · Do unrelated flashes displace events from six memory slots?

**Passed for isolated flashes** · [Plan](../tasks/00503-cursor-flash.md)
· [Implementation](../dev/cursor_flash.py)
· [Verifier](../dev/cursor_flash_verify.py)
· Code `cf92d20d` · Complete · source `exp/vm-00488`

With one-frame flashes, a three-frame median recovered every board
and command on **288/288 mazes**. Ranking raw pixel changes
passed **2/288**. With two-frame flashes both methods fell to **0/288**.
The filter favors changes that persist. Here every command lasts
two frames, so persistence happens to distinguish the game from
the isolated flashes.

[Interactive comparison](/home/user/data/research/visual-motor-agent/exp_00488/comparison.html)
· [Video](/home/user/data/research/visual-motor-agent/exp_00488/videos/forecast.mp4)
· [Verified scores](/home/user/data/research/visual-motor-agent/exp_00488/out/verified.json)

## What counts as a remembered event?

Use all 288 [V487](../00487-cursor-patches/README.md) mazes, including
143 with cursor and goal overlap. The cursor moves out and back,
then pushes twice against a wall, or does those two things in the
opposite order. The other commands are missed clicks. The two bursts
fall in the same half on crowded mazes and different halves on spread
mazes. Each burst fills one aligned group of four frames or crosses
two groups when shifted.

Score the same 56 frames in both packings. A maze passes only if the
cursor, goal, walls and command all match in every frame of both
orders and both packings. Read the board with tile templates and the
command from the brightest lamp, rejecting ties. Lamp texture and
the white bar above the lamps are outside this physical score.

Add eight one-frame flashes (Single) or four two-frame flashes
(Paired), each covering the same 4 × 48 pixels. Draw one schedule
per maze and condition independently of game events. Reuse it
across orders and packings, keeping coincidences. Of 2,304 lit
frames counted once per maze schedule, 332 on Single and 321 on
Paired coincided with a game event. The total changed area matches.
Duration, burst count and placement vary together.

## Selecting four groups

Inspect all 64 observed frames before selecting. Save four groups
individually, plus one rounded mean of the remaining groups in each
half. Always store the original observations, including flashes.
Only the ranking changes.

* **Raw** ranks groups by squared pixel distance from their half's
  mean, as in V487.
* **Median** applies Raw after taking each pixel's median over the
  preceding, current and following frames, repeating edge frames.
* **Balanced** divides each 4 × 4 patch's contribution by its total
  across the history. A large bar still affects twelve patches.
* **Mask** knows the bar's location and hides it for ranking.
  **Random** draws four groups once per maze. **Full** stores all
  sixteen groups as a lossless reference.

![Complete mazes by layout, duration and selection rule](images/accuracy.png)

Each entry gives crowded / spread mazes, out of 144 each.

| Policy | Clean | Single | Paired |
|---|---:|---:|---:|
| Full | 144 / 144 | 144 / 144 | 144 / 144 |
| Raw | 144 / 144 | 1 / 1 | 0 / 0 |
| Median | 144 / 144 | 144 / 144 | 0 / 0 |
| Balanced | 144 / 144 | 40 / 30 | 10 / 9 |
| Mask | 144 / 144 | 144 / 144 | 144 / 144 |
| Random | 0 / 0 | 0 / 0 | 0 / 0 |

Median cleared the primary threshold of 137 per stratum on Clean
and Single. On Single it beat Raw by 143 and Random by 144 in each
stratum, above the required 29. Balanced failed on both durations.
On Single it recovered every aligned history, yet the shifted
packing lost 345 lamp readings. Looking only at aligned frames
would have hidden that failure.

The saved Median packets matched Mask byte for byte on Single and
Raw on Paired. Mask always chose the clean Raw groups. A command
uses the same lamp and texture on both frames, and the cursor's
displacement also lasts two frames. The median removes isolated
bar pixels while preserving these game signals. It also preserves
the paired bar. A meaningful one-frame signal would face the
same bias as an isolated flash.

## Events and physical errors

Each pair below gives aligned / shifted counts across both maze
groups and both orders. **Kept** counts event frames assigned an
individual group. **Intact** counts histories with all eight event
frames physically correct. Cursor and lamp columns count field
errors out of 32,256 frames per packing. The idle column counts
any wrong physical field on a missed-click frame, including ties.
It overlaps the field columns. Goals and walls had zero errors.

| Condition and policy | Kept / 4,608 | Intact / 576 | Cursor errors | Lamp errors | Idle errors / 27,648 |
|---|---:|---:|---:|---:|---:|
| Full and Mask, all conditions | 4608 / 4608 | 576 / 576 | 0 / 0 | 0 / 0 | 0 / 0 |
| Clean Raw, Median and Balanced | 4608 / 4608 | 576 / 576 | 0 / 0 | 0 / 0 | 0 / 0 |
| Single Raw | 3172 / 2341 | 284 / 6 | 316 / 478 | 1440 / 2275 | 4 / 8 |
| Single Median | 4608 / 4608 | 576 / 576 | 0 / 0 | 0 / 0 | 0 / 0 |
| Single Balanced | 4608 / 4263 | 576 / 243 | 0 / 0 | 0 / 345 | 0 / 0 |
| Paired Raw and Median | 1948 / 1603 | 99 / 2 | 644 / 712 | 2660 / 3005 | 0 / 0 |
| Paired Balanced | 4604 / 3954 | 575 / 98 | 0 / 0 | 4 / 654 | 0 / 0 |
| Random, all conditions | 1144 / 1072 | 32 / 0 | 866 / 890 | 3472 / 3544 | 8 / 8 |

## Which groups received individual slots?

Each packing has 2,304 individual slots across 576 histories.
Counts are aligned / shifted.
“Both” means a four-frame group touched a flash and an event.
They can occur on different frames. Shifted events require all
four individual slots to retain every event frame separately.
On Single, Raw spent 1,255 shifted slots on flashes alone.
Median spent none there.

| Condition and policy | Event only | Flash only | Both | Neither |
|---|---:|---:|---:|---:|
| Clean, all ranked policies | 1152 / 2304 | 0 / 0 | 0 / 0 | 1152 / 0 |
| Clean Random | 286 / 548 | 0 / 0 | 0 / 0 | 2018 / 1756 |
| Single Raw | 171 / 64 | 1511 / 1255 | 622 / 985 | 0 / 0 |
| Single Median and Mask | 530 / 1118 | 523 / 0 | 622 / 1186 | 629 / 0 |
| Single Balanced | 530 / 832 | 1150 / 339 | 622 / 1133 | 2 / 0 |
| Single Random | 140 / 272 | 896 / 812 | 146 / 276 | 1122 / 944 |
| Paired Raw and Median | 101 / 22 | 1815 / 1544 | 386 / 735 | 2 / 3 |
| Paired Balanced | 765 / 983 | 1151 / 569 | 386 / 751 | 2 / 1 |
| Paired Mask | 766 / 1508 | 304 / 0 | 386 / 796 | 848 / 0 |
| Paired Random | 192 / 378 | 594 / 534 | 94 / 170 | 1424 / 1222 |

## What happened to the flashes?

Count a lit frame as restored only when all 192 bar pixels return
white at that time. Each Single frame is a whole flash. The last
column counts Paired bursts with **both** frames restored together,
from a [separate packet tally](/home/user/data/research/visual-motor-agent/exp_00488/flashes.json) using [this script](../dev/inspect_cursor_flash.py). Counts again give aligned / shifted.
These are positive recoveries only. They do not measure false alarms.

| Policy | Single frames / 4,608 | Paired frames / 4,608 | Complete pairs / 2,304 |
|---|---:|---:|---:|
| Full | 4608 / 4608 | 4608 / 4608 | 2304 / 2304 |
| Raw | 2369 / 2460 | 3979 / 3963 | 1792 / 1754 |
| Median | 1209 / 1256 | 3979 / 3963 | 1792 / 1754 |
| Balanced | 2008 / 1666 | 2868 / 2352 | 1334 / 1086 |
| Mask | 1209 / 1256 | 1123 / 1282 | 466 / 560 |
| Random | 1082 / 1142 | 1138 / 1122 | 480 / 434 |

## Storage and elapsed time

**Every full history still fits within the six-slot byte allowance.**
Full reserved 65,552 bytes and used at most 12,592. Each six-slot
policy reserved 24,592. The unpadded size includes 16 lookup bytes,
the first retained image, a 32-byte mask for each later stored
frame and 16 literal bytes per 4 × 4 patch differing from that first
image. Full adds exactly 1,536 bytes for eight lit frames with
twelve changed patches each. This comparison isolates slot choice.
A system limited only by bytes could retain every frame here.

Mean and maximum bytes are per record. Seconds cover one CPU pass
over 1,152 histories per row. Select includes filtering and ranking.
Build copies the four groups and forms the two averages. Write
includes packing and load includes decoding. Read decodes the game
fields and extracts examples, plus the bar check for six-slot
policies. Separate consistency checks are in the logs. These are
individual runs with one CPU thread, unsuitable for speed rankings.

| Input and policy | Mean bytes | Max bytes | Select | Build | Write | Load | Read |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean Full | 10,958.5 | 11,056 | 0.000 | — | 1.052 | 0.772 | 0.944 |
| Clean Raw | 7,119.5 | 7,216 | 0.875 | 0.211 | 0.406 | 0.324 | 0.353 |
| Clean Median | 7,119.5 | 7,216 | 1.583 | 0.202 | 0.404 | 0.322 | 0.359 |
| Clean Balanced | 7,119.5 | 7,216 | 2.513 | 0.206 | 0.397 | 0.325 | 0.362 |
| Clean Mask | 7,119.5 | 7,216 | 1.089 | 0.219 | 0.406 | 0.333 | 0.361 |
| Clean Random | 8,683.5 | 12,880 | 0.002 | 0.210 | 0.409 | 0.330 | 0.360 |
| Single Full | 12,494.5 | 12,592 | 0.000 | — | 1.053 | 0.775 | 0.931 |
| Single Raw | 9,899.2 | 15,984 | 0.949 | 0.208 | 0.409 | 0.334 | 0.359 |
| Single Median | 9,848.7 | 11,632 | 1.604 | 0.209 | 0.403 | 0.330 | 0.353 |
| Single Balanced | 9,431.2 | 11,632 | 2.395 | 0.207 | 0.404 | 0.331 | 0.354 |
| Single Mask | 9,848.7 | 11,632 | 0.860 | 0.210 | 0.407 | 0.333 | 0.355 |
| Single Random | 11,562.9 | 17,264 | 0.002 | 0.207 | 0.411 | 0.342 | 0.355 |
| Paired Full | 12,494.5 | 12,592 | 0.000 | — | 1.053 | 0.776 | 0.921 |
| Paired Raw | 10,497.2 | 15,472 | 0.951 | 0.212 | 0.405 | 0.336 | 0.359 |
| Paired Median | 10,497.2 | 15,472 | 1.700 | 0.213 | 0.424 | 0.337 | 0.363 |
| Paired Balanced | 9,736.6 | 12,336 | 2.409 | 0.203 | 0.405 | 0.336 | 0.355 |
| Paired Mask | 9,982.7 | 11,632 | 0.875 | 0.197 | 0.408 | 0.333 | 0.359 |
| Paired Random | 11,649.9 | 17,072 | 0.002 | 0.206 | 0.409 | 0.349 | 0.351 |

## Verification and reproduction

Full recovered all 301,989,888 input pixels per condition and all
572 overlap pairs per packing. Substituting the other order and
copying idle frames each passed zero of 1,152 histories per
condition. The independent parser checked routes, original slot
content, masks, used bytes and physical readouts. The test suite passed
81 cases. Viewer checks passed at seven widths from 320 to 1,440
pixels. All 924 video frames decoded.

Use the project environment and V486 source archive. Require
[admission](../tasks/00503-cursor-flash.json) before the second stage.

```sh
work=$(mktemp -d)
make OUT="$work" test preflight
make OUT="$work" run
```

## Next

Test whether a later question can recover a one-frame event when
both useful and distracting changes have the same duration.
Keep the lossless patch archive as a control. This study uses whole
observed histories, one schedule per maze per duration and a fixed
location for the bar. It gives no evidence yet about online
selection, learned vision, forecasting or navigation.
