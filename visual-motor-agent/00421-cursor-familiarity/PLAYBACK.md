# Supplementary playback check

Added after seeing the Slow control at 100k and the frozen loop checks. This is an exploratory follow-up to the [original plan](../tasks/00436-cursor-familiarity.md). It does not change the training rule, checkpoint selection for retention or primary decision.

Freeze both longer runs at cumulative 100k and 150k. Also check the failed Lit predictor from the Stuck probe. Replay the same Standard games with and without the familiarity rule. Retain the byte-rounded command reader and identical test lights. Compare the same 180 reserved starting layouts. Count changes to individual commands and how many first targets and pairs were gained or lost. Never feed these games to training.

After the main run, from this folder with the same exported OUT, run the supplementary check.

~~~bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ~/venvs/vm-gpu/bin/python -Bu ../dev/cursorfade_playback.py --out "$OUT" \
  --vision "${DATA:-$HOME/data/research/visual-motor-agent}/exp_00222"
~~~
