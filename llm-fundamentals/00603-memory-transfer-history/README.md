# F603 · Return after two handovers

[Protocol](../tasks/00591-memory-transfer-history.md) · [Admission checks](../tasks/00591-memory-transfer-history.json) · [Offline replay](/home/user/data/research/2027-01-01-continuous/transfers.html) · [Try a journal](../../CONTINUOUS_MEMORY.md)

**Ordered records gave 2,044/2,048 correct answers with the right evidence. Direct English gave 704. A grammar rule gave 2,048.** Qwen extracted both sides of most handovers from one sentence. The program supplied the activity, event type, round, box and read sequence. This shows that a small, inspectable memory works under that division of labor. It leaves the hardest question open. Can the reader decide which evidence it needs?

## What changed

[F602](../00602-memory-transfer-roles/README.md) supplied one event address. Here one growing journal receives two handovers per box, two boxes at a time, actor locations with updates and a late reveal of both contents. Each visible activity has a unique key. Histories share one index. Two concurrent boxes involve the same people. In the first transfer A gives a box to B. In the second B gives it to C. To rule out reading only the end, swap A with the other box's original owner. Keep the suffix unchanged. The original owner's current city must change too.

There are 64 paired histories per verb family and 16 questions per pair. The second family repeats the same situations with **handed** and **took** replacing **gave** and **received**. Each family has 378 distinct transfer sentences. All 24 main names are new to these F602 probes. Verbs and names can of course be in Qwen pretraining. Eight other names occur in the 8-pair pilot per family. Reused words, pairs and the shared writer limit independence.

### What the model did

For each numbered handover the frozen F602 prompts request one name before and one after the event, separately, before seeing the object. Take the unrestricted first token, treating an exact tie as unreadable. Save the two strings. No model update or role correction. The questions ask for the initial, intermediate and final owners and the initial owner's latest city. The city lookup uses the actual predicted name, even when wrong. The intermediate answer requires agreement on both sides. Responses never become observations.

The direct English arm sees all 12 relevant observations in order, both boxes and a question, with the correct activity supplied. It also emits one unrestricted token. Each arm spends eight logical calls per history. Qwen calls are independent, grouped by length for throughput. They share neither attention nor hidden state. The archive is replayed chronologically with each prediction available only on its event. This is an offline evaluation of a causal interface. The [CLI](../dev/handover_cli.py) also works incrementally.

## Valid questions

Strict scoring requires both the right answer and source stamps for indexed arms. No correct answer used a wrong path. English gets answer credit without a proof. A complete pair requires both versions, both boxes and all four questions correct. Counts for each question are out of 256.

| Verbs | Method | Initial | Middle | Final | City | Total /1,024 | Pairs /64 |
|---|---|---:|---:|---:|---:|---:|---:|
| gave, received | Record | 256 | 254 | 256 | 256 | 1,022 | 63 |
| | English | 46 | 127 | 133 | 41 | 347 | 0 |
| | Stale visit | 256 | 254 | 256 | 0 | 766 | 0 |
| handed, took | Record | 255 | 256 | 256 | 255 | 1,022 | 63 |
| | English | 36 | 134 | 132 | 55 | 357 | 0 |
| | Stale visit | 255 | 256 | 256 | 0 | 767 | 0 |
| Either, separately | Grammar | 256 | 256 | 256 | 256 | 1,024 | 64 |
| | Subject first | 128 | 72 | 128 | 128 | 456 | 0 |
| | Empty journal | 0 | 0 | 0 | 0 | 0 | 0 |

* In each family 63 pairs improved over direct English and none worsened. Paired difference 98.44 percentage points, 95% interval 95.31 to 100, resampling whole pairs 5,000 times at seed 6030. This measures the whole decomposition against one prompt. English got a harder reasoning problem. The empty journal always declines by construction.
* Before and after were correct on 256/256 for each verb and side except **received** after (254) and **handed** before (255). Bill receiving from Ted caused a tie. Bill receiving from Carl produced Carl in both fields. Both errors prevented agreement with the second transfer. Anne handing to Ann caused the other tie, costing the original owner and her city. All four failures were refusals on valid cases, two per family. Supplying the true record addresses gave 1,022 and 1,023 answers respectively. The city address reveals the correct person, explaining the one extra answer.
* Each family correctly requested evidence on all 256 missing reports and all 256 conflicting reports. Duplicates gave 256 and 255 correct answers. Early questions used the visible box color before the contents were known. The later duplicate and conflict tests reused cached predictions of identical sentences. These are separate checks of the interpreter. A valid update supersedes the old visit. Conflicting reports with equal authority about one incident persist as two witnesses.

## Cost and limits

The main run used 2,048 Qwen calls per neural arm, 65,536 versus 252,928 input positions and 9.19 versus 26.75 seconds for ordered roles versus English after model load. Peak allocated GPU memory was 6.65 GB. Ties cost two role outputs and 74 direct outputs. The auxiliary probes reused 2,048 role outputs worth another 65,536 input positions. Their 2,560 lookups visited 30,415 nodes. No timing advantage over the grammar rule is claimed.

The main record arm issued 5,118 lookups and visited 60,935 nodes, maximum 14 per lookup. The journal including the auxiliary reports held 4,096 observations in 531,709 bytes before in-memory index overhead. Insertion used 78,906 comparisons including agreement checks, maximum 28 per write. Rebuilding the tree from a local file took 0.28 s in one measurement. Bounded keys and bounded reads use O(log N) work per event, O(N log N) over the stream and O(N) storage. This concerns the archive. Model attention stays dense.

The probe supplies activity identity, four question types, a two-round world, fixed wording and an exact contents declaration. An old answer at a supplied time is easier than recognizing a returning activity from clues. The grammar rule knew every template and remained the strongest control. No evidence here for a learned search policy, general natural language memory or recovery from a bad extraction.

## Reproduce

[Journal](../dev/continuous.py) · [Generator](../dev/handover_cases.py) · [Interpreter](../dev/handover_stream.py) · [Inference](../dev/handovers.py) · [Replay and scores](../dev/handover_trial.py) · [Pilot](../dev/handover_checks.py) · [Independent audit](../dev/handovers_audit.py) · [Viewer](../dev/handovers_page.py) · [Logs](/home/user/data/research/llm-fundamentals/exp_00603/001_history/)

Frozen Qwen2.5-3B-Instruct at F590 revision `aa8e7253`, BF16, Torch 2.10.0+cu128, Transformers 5.2.0, RTX 3090, batch 32, seeds 10603 and 603. Code at `7ce32873`, integrated tag `exp/00603`. From this directory with the F590 environment, use a fresh destination.

```sh
export OUT=$(mktemp -d)
make fetch test pilot
make run verify audit
make page PAGE="$OUT/transfers.html"
make demo
```

The pilot passed all 512 prompt checks, all literal and supplied decisions, 32 checks per verb and role and the damaged controls. Every saved question retained its evidence at its cutoff after later writes and process-independent replay. The GPU replay produced byte-identical rows, journals and scores on both splits. The independent CPU audit rebuilt scores, intervals and stamps, rejecting seven corruptions per split. The offline viewer passed 3,584 selections at both desktop and mobile widths. Open probes only.
