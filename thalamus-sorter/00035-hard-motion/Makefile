# Task 00009. CPU only, NumPy.
DEV := ../dev
PY ?= $(DEV)/venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $(PY) -Bu
BASE ?= $(HOME)/data/research/thalamus-sorter/exp_00034/001_cue_motion/evidence.npz
ifeq ($(origin OUT), undefined)
ifeq ($(MAKECMDGOALS),verify)
OUT := $(HOME)/data/research/thalamus-sorter/exp_00035/001_hard_motion
else
OUT := $(shell $(CPU) $(DEV)/output_name.py 35 hard_motion)
endif
endif

.PHONY: all test run verify
all: test run

test:
	cd $(DEV) && $(CPU) -m unittest -v test_hard_motion

run:
	$(CPU) $(DEV)/hard_motion.py --base "$(BASE)" --out "$(OUT)"

verify:
	$(CPU) $(DEV)/hard_motion.py --base "$(BASE)" --verify "$(OUT)"
	$(CPU) $(DEV)/check_hard_motion.py --base "$(BASE)" "$(OUT)"
