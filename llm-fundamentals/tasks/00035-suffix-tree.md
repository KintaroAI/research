# 00035 · How far can local counts go?

**2026-12-27** · [F00048](../00048-suffix-tree/README.md)

The saved neural bank in F00047 had eight letters of context and a running
belief about which predictor to trust. Its alternative used counts for only
four letters plus the same final neural bank. Try one pooled learner with
branches of up to eight letters and a simple rule for sharing predictions.
It gets no information about which source, visit or training phase it sees.

## One branch for each observed ending

Use one pass of each normalized F00042 text in order S then G. Include exactly
the F00042 training windows. Carry all counts across the change with no
updates on a made-up join between texts. Each training target increments one
next-letter count at each suffix length 0 through 8. Store each observed
context and answer in a sparse table. Count how many entries and bytes an
actual packed implementation uses for inference. No examples are needed
after the counts are formed. A rare long ending may still expose a passage.

Start with uniform probability 1/27. For each length in ascending order
read the total T, number D of distinct observed answers and count C of this
answer at the active context. If it exists, replace the current estimate p
by (C + D p)/(T + D). Otherwise leave p alone. This is interpolated
Witten–Bell smoothing. Every step uses only local counts and the shorter
parent's distribution. No prediction from another source model.

Compare in the same forward sweep.

- **Flat four** and **flat eight** use one length only with 0.1 pseudocount
  per answer and a uniform fallback.
- **Tree four** uses the interpolated prediction at length four.
- **Tree eight** uses the full recursion. This is the primary model.
- **Four passes** multiplies every observed count by four before interpolation
  at all levels. This checks what changes if every repeated neural training
  example counts as independent evidence. Check the flat four result with
  four passes against F00042 and every mixed F00046–47 condition.

## Decision

First compare pure S and G tests before and after adding G, including old
damage. If Tree eight fails to beat the uniform distribution on either
final test, stop. Also stop if its equal-weight mean exceeds the better of
F00042's single cumulative table and 20,000 neural models by 0.10 or more.
Require exact previous data identities and independent spot checks using
literal strings and normalized distributions. Halt on a failed check.

Score the frozen final learner once on each F00046–47 condition, including
all cuts and both lengths. Against the better of Pair and Hybrid separately
in each condition, require Tree eight to win by at least 0.02 bits per
character on both long ordered starts and finish within 0.02 on each of
the other ten. Separately ask whether it beats both Tree four and flat
eight on every stream. Report final pure scores, old skill cost and all
failed conditions even if the mixed comparison passes. One pass versus
four is a data-efficiency comparison. This test cannot demonstrate
generation quality, semantic understanding or protection of opposing rules.
