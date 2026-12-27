# Task 00008. CPU only, NumPy.
DEV := ../dev
PY ?= $(DEV)/venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $(PY) -Bu
ifeq ($(origin OUT), undefined)
ifeq ($(MAKECMDGOALS),verify)
OUT := $(HOME)/data/research/thalamus-sorter/exp_00034/001_cue_motion
else
OUT := $(shell $(CPU) $(DEV)/output_name.py 34 cue_motion)
endif
endif

.PHONY: all test run verify
all: test run

test:
	cd $(DEV) && $(CPU) -m unittest -v test_cue_motion

run:
	$(CPU) $(DEV)/cue_motion.py --out "$(OUT)"

verify:
	$(CPU) $(DEV)/cue_motion.py --verify "$(OUT)"
	$(CPU) $(DEV)/check_cue_motion.py "$(OUT)"
