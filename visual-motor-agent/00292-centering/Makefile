# Task 00307. Use an empty OUT and vm-00222 and vm-00243.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00292
VISION ?= $(DATA)/exp_00222
TAPE ?= $(DATA)/exp_00243/tapes/discs_s1/frames.npy
PARENT ?= $(DATA)/exp_00290
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
MOTION = --tape "$(abspath $(TAPE))"
MODEL = $(DEST) $(MOTION) --vision "$(abspath $(VISION))"

.PHONY: test inputs check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_centering_*.py tests/test_spread_*.py tests/test_suffix_*.py tests/test_cross_*.py tests/test_shared_vision.py
inputs:
	cd ../dev && $(CPU) centering_model.py $(MODEL)
check:
	cd ../dev && $(CPU) centering_check.py $(MODEL) --parent "$(abspath $(PARENT))"
media:
	cd ../dev && $(CPU) centering_media.py $(DEST) $(MOTION)
run:
	$(MAKE) inputs
	$(MAKE) check
	$(MAKE) media
