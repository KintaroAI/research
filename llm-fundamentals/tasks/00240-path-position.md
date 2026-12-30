# F252 · Can position codes repair longer prompts?

[F249](../00249-path-length/README.md) found that native Dense
itself lost nearly all paired recall on longer inputs, with a
large increase in ordinary loss. Freeze the same two trained
starts. Keep its BF16 kernels, prompts, scoring and 4090. No
training, new report cases, timing, closed exam or extra length.

## One code table per declared capacity

Use position i starting at zero. Original channel pairs add
0.015 times sine and cosine at phase i times angular frequency
f. The serving configuration declares capacity L in advance
and uses a fixed table for a whole prompt, including each
prefix. Let r = L / 8192.

* **Native** uses the original phases, as in F249.
* **Wrap** looks up the code at i modulo 8192. Distant addresses
  can share a code. Keep every key distinct.
* **Selective** uses phase i × f / r^a. Let a increase linearly
  from 0 to 1 in log wavelength between 512 and 4096 bytes,
  clipping outside that range. Wavelength is 2π/f. Keep the
  shortest waves intact.
* **Uniform** divides every phase by r.

All rules must reproduce exact original codes at 8K. At a fixed
width each requires linear work to prepare a table. Keep true
chronological addresses, the mask, tree geometry and Key4
budget unchanged. No future text, gap or question positions
enter the model. Switching capacity during a stream could change
old codes and lies outside this test.

## Select once using Dense pilots only

Use the eight separate F249 name pilots and eight ordinary
windows disjoint from its report. The latter take contiguous
32K segments from F146 open report rows 920–951 in order.
For each window score only its last 8,192 next-byte targets.
Use the matching suffix of each 32K prompt at shorter lengths.
Earlier text can include the candidates.

1. At 8K check the original Dense readers on both starts.
   Also feed the same 8K pilot bytes using only the last
   8K **native position codes** of the 16K or 32K table.
   This offset-only control tests position beyond the training
   range in isolation. Run native full prompts too. Keep all
   diagnostic results.
2. Test the three repairs on 16K and 32K Dense pilots. A viable
   rule requires at least two of eight paired wins, positive
   median spelling influence and at most 1.0 average bit per
   byte in **every** start and length. This screens out gross
   failures. Require the same at 8K for baseline qualification.
3. Choose a **single** viable rule by highest worst-case win
   count across both starts and lengths, then highest total wins,
   then lowest mean BPB. Break exact ties in order Selective,
   Wrap, Uniform. Lock this table rule before any repaired
   report evaluation. If none qualify, stop with no comparison.

Pin F249 scores, weights, data and code. Apply the
[setup checks](00240-path-position.json), including original
8K codes, independent formula checks at long positions, causal
edits, direct FP64 attention on rounded states and the measured
effect of disabling the search. Use all arms on pilots to check
implementation only after Dense selection.

## Matched scoring

Use the exact F249 report indices, all 128 stories and 32
windows per length. Reuse its verified native Dense controls
and all its 8K baselines. At 16K and 32K evaluate the selected
rule on Dense first. Requalify each length independently on
both starts. Require at least 64 strict pairs, positive median
influence and average BPB at most 0.05 above the corresponding
8K Dense average. This last guard prevents a collapsed language
model passing on name recovery alone. Report failures and
skip search at affected lengths.

For an eligible length apply the same selected codes to Recent
and Key4. Keep all three F249 thresholds on each start. Key4
must reach 80% as many paired wins as repaired Dense with
positive median influence, gain at least five percentage points
over repaired Recent with positive lower 95% bound, and pay at
most 0.005 BPB over repaired Dense. Use 5,000 paired whole-story
and whole-window bootstrap draws with seed 249 as before.
Repeat the diagnostic of the 114 always-pooled cases. Report
changes against native controls, intervals and gaps. The same
open cases have informed this study. This tests fixed name
gaps at longer positions, without testing 32K retrieval.

Recount decisions independently on CPU. Reload checkpoints and
rescore measured report arms using alternate FP64 reductions,
within 1e−6 bits per spelling and 1e−8 BPB per window. A
qualified Key4 miss is negative. Otherwise a blocked length
means inconclusive transfer. Require both longer lengths on
both starts for success. Stop for failed prerequisites,
missing or inconsistent evidence or ten GPU minutes total.
