# F152 · Does one remote name affect the next mention in a story?

**Amendment · 29 December 2026, 07:26 UTC, before pilot or scoring.**
F149 Dense collapsed by 70k and cannot supply stable checkpoints.
Use final verified healthy [F154](../00154-story-small-rate/README.md)
checkpoints for every reference to the F149 reader below. The only
training change is the common rate multiplier. All methods, thresholds
and stories remain fixed. If the replacement pair is unstable stop
without scoring. See `9553538d` for the original registration.

**29 December 2026.** The [F143](../00143-crossed/README.md)
story loss changed little when we erased pooled history. Copying
one byte among noise was hard even for Dense in
[F147](../00147-typed-cue/README.md). Use a balanced intervention
on natural prefixes with the frozen [F149](../00149-story-rate/README.md)
readers. No new training or checkpoint selection on this test.

## Data and probes

Use only open TinyStories data01, unused in F146 and F149. Inspecting
counts before model scoring gave 225 potential examples beyond a
640-byte gap before strict filtering. Skip any normalized duplicate
of a story used in F146 training, validation or reporting. Use the
same normalization as F146. Do not open any closed tasks.

For each case use the first and second exact whole-word occurrences
of a name. Exclude prefixes where the other name appears, or an
uncased or embedded occurrence of either name creates extra evidence.
Stop the prefix just before the second name. Ensure the complete
candidate fits within 2,048 bytes. The fixed name pairs are Lily/Lucy,
Tom/Sam, Ben/Max, Mia/Amy, Tim/Bob, Anna/Emma, Sara/Rose, Jack/John.
These are short names of identical byte length within pair. With
multiple options use the largest gap, then list order. Keep at most
one example per story and no duplicate prefix.

Count the gap from the end of the first name to the beginning of
the second, in bytes. Use four strata 0–127, 128–255, 256–511 and
640 or more. Keep the first 128 eligible story prefixes in file
order for each. Use no outcomes or labels to select examples beyond
these criteria. These are conditional samples. Plot type, language
and the name distribution can differ across strata.

Replace the first name in each prefix by each of the pair, keeping
every other byte unchanged. For each resulting prefix measure the
teacher-forced log probability of each candidate name. Score only
its own bytes. The model never gets the future continuation.
Use the original F149 2,048-byte capacity with right padding. Every
case therefore contributes two contexts, four candidate scores and
one independent story unit. Both possible earlier names are always
equally frequent even when the source stories strongly prefer one.

## Decisions

For contexts A and B let d(A), d(B) be the log2 probability of name
A minus that of name B. **Both correct** requires d(A)>0 and d(B)<0.
The main endpoint is this fraction out of 128 in the 640+ group.
Also report accuracy out of 256 contexts with half credit for ties,
the paired influence (d(A)−d(B))/2 in bits, its median, the number
with positive influence, wrong-way reversals and accuracy on the
original variants. Use paired 95% bootstrap intervals resampling
stories 5,000 times (seed 152). Report both training starts separately.
Within a seed, use the same resamples for all models.

Compare final Dense, Cross and Cross with remote means erased, on both
starts. Include Exact, Local, Tree and Small when trained. Compare
the effect of removing older summaries in Tree as well. The primary
question concerns Cross. Call evidence of **useful remote copying**
only if at least half of far pairs have both names right on each
start, median influence is positive, and the lower bound for the gain
in both-correct over erasure is positive. A threshold of half the
pairs ensures that at least half of the inputs support both alternatives,
even in the presence of name priors. Report smaller changes as partial
evidence only. Credit a deficit to restricted attention only if both
Dense and Exact clear half on both starts and Exact leads Cross by
at least 10 percentage points with positive lower bound on both.
If only one start passes, call it inconclusive. No broad claim about
semantic comprehension, other lengths or ordinary frequency.

## Prerequisites

Require stable Dense and Cross training. Independently validate
the context and score construction, candidate lengths, all four
groups and the F149 checkpoint identities. Feed a perfect name copier
and a prior-only scorer through the same comparison. Expect 100% versus
50% context accuracy, 100% versus zero both-correct. Reverse both
names and check zero accuracy. Suffix perturbations must leave
candidate scores unchanged. Check logits with the cached and parallel
reader on real prompts. Before full scoring, test 32 independent near
examples per start from a disjoint set with both primary models.
Require at least 75% context accuracy for Dense and Cross. Verify
the far erased model cannot depend on the first name. Each local
layer reaches one extra block, so four layers cannot see across
the 640-byte gap. Stop if any prerequisite fails, including missing
counts or a broken control. Use FP64 CPU or FP32 deterministic
reference for equivalence and precision diagnostics. Record runtime.

Use data01 file order. Keep the next 32 eligible near examples after
the 128 report examples. Exclude a prefix if either name also occurs
there as a substring, regardless of case. Count at most one target per
story and keep the first of duplicate normalized templates, replacing
the first name by a placeholder when checking prefix uniqueness.
For scoring force identical byte offsets, right pad to 2,048 and use
FP32 on the 4090 with TF32 off. The cached check uses one real held
near-pilot example for each primary reader and start in FP64 with
absolute error at most 1e-7 on candidate logits. Verify one real far
case per fit by direct attention in FP64. Include the entire target name
in the score, starting at the logit of the preceding input byte.
Run only after verified stable F149 primaries. Stop within 45 minutes.

**Control eligibility · 07:32 UTC, before F154.** Require all four
primary fits to pass stability. Include each optional reader only
when both training starts finish and pass the same stability test.
List omissions in the verified results. If Exact is unavailable,
leave the deficit decision untested. An unrelated failed control
cannot invalidate data from a healthy primary pair.
