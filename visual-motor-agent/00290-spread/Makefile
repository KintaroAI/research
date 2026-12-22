# Task 00305. Use an empty OUT and vm-00222 and vm-00243.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00290
VISION ?= $(DATA)/exp_00222
TAPE ?= $(DATA)/exp_00243/tapes/discs_s1/frames.npy
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
MOTION = --tape "$(abspath $(TAPE))"
MODEL = $(DEST) $(MOTION) --vision "$(abspath $(VISION))"

.PHONY: test inputs score check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_spread_*.py tests/test_suffix_*.py tests/test_cross_*.py tests/test_shared_vision.py
inputs:
	cd ../dev && $(CPU) spread_inputs.py $(MODEL)
score:
	cd ../dev && $(CPU) spread_run.py $(DEST)
check:
	cd ../dev && $(CPU) spread_check.py $(MODEL)
media:
	cd ../dev && $(CPU) spread_media.py $(DEST) $(MOTION)
run:
	$(MAKE) inputs
	$(MAKE) score
	$(MAKE) check
	$(MAKE) media
