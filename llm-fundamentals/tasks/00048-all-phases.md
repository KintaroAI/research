# 00048 · Can every excerpt start a useful comparison?

**2026-12-27** · [F00061](../00061-all-phases/README.md)

Change just the launch schedule of [F00060](../00060-transition-alarm/README.md).
Instead of starting a new short-lived copy every eight excerpts, start
one every excerpt after the same warmup. This gives all 16 phases a chance
to signal a change. More chances can also mean more false alarms. Keep
the threshold fixed and measure both risks.

## One online detector

Use lowercase letters and space. Each row contains 129 observed ASCII
characters and yields 128 within-row transitions. The stable table counts
all preceding transitions with 0.5 added to each of its 27 × 27 cells.
Start the first copy after 128 completed rows, immediately before scoring
row 129. Each new copy has 512 virtual transitions proportional to the
stable joint table at birth. It begins with the same conditional forecasts.

Each active copy earns the base-two log likelihood of the full excerpt
under its previous conditional probabilities minus that of the stable
model. Add this to its own running gain. Score every forecast before
updating either table. Include the 16th score and retire the copy before
the next excerpt. At most 16 short tables run alongside the stable one.
Keep the first crossing strictly above 64 cumulative bits. No threshold
or lifetime search, replay, text labels, boundary input or neural fitting.

Implement a reusable `Alarm` in `dev/all_phases.py`. Calling
`observe(row)` on one 129-element uint8 NumPy array of ASCII bytes returns
the maximum **current** cumulative gain across copies, zero during warmup.
Keep `.first` at None until a crossing, then the one-based count of
observed updates at the first crossing, without any caller-supplied offset.
Continue updating and returning current values after a crossing.

## Stages and stops

Every schedule retains all scores through 32 excerpts after the change,
even after an early crossing. A pass requires no crossing up through the
last familiar excerpt and a first crossing on novel rows 1 through 32,
inclusive. Never reset at a change. Every direction and phase must pass
its stage. On a failed stage record every result from that stage and
skip subsequent stages.

1. Use the same F00060 original shuffled Shakespeare to TinyStories and
   reverse schedules, 6,144 familiar rows and 32 novel rows. Require the
   original two lanes embedded in this detector to reproduce the F00060
   scores and timing. Compare both detectors' delays and false alarms.
2. Repeat the F00060 shifted test on independent permutations seeded
   2751 and 2752 for Shakespeare (S) and GPT-4 TinyStories (G). For both
   SG and GS cut 0 through 15 rows from the end of the first source to
   test every phase. Require the original two lanes to reproduce F00060
   on all archived schedules, including misses.
3. If both stages pass, test four unseen schedules. Use seeds 2781 and
   2782 for S and G, then seeds 2791 and 2792. Run both directions with
   6,144 familiar excerpts and 32 novel excerpts, without phase cuts.
   All four must also pass to recommend a shuffled online trial.
4. Only after those three passes, repeat the F00060 stress tests in both
   directions on document-order S and G and on the original shuffled G
   and GPT-3.5 TinyStories (H). Report timing, early alarms and misses as
   diagnostics. A signal between two kinds of stories might spend memory
   unnecessarily. These checks do not change the shuffled verdict.

## Verification and scope

Verify exact input order, original lane trajectories and crossing outcomes
for all shared archived schedules. Rebuild from scratch and independently
check every prefix using a second implementation, including the timing of
births and expiry. Require exact crossing decisions and delays. Allow
at most 1e-7 bits absolute error for independent arithmetic. Stop on
source, archive, timing or numerical mismatches. Reusing a common prefix
within a test is allowed if each continuation starts with a complete,
isolated copy of the detector state and matches the independent replay.

Run on CPU only with at most three threads. Archive traces and checksums,
show the trajectories in an offline viewer, and report retained numerical
storage and comparison cost separately from evaluation logs. These are
new orderings of familiar open text. Even clean detection cannot establish
that another model is needed or that the old prediction skill survives.
