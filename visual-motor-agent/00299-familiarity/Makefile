# Task 00314. Run in an empty OUT.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00299
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
PARENT ?= $(DATA)/exp_00290
TAPE ?= $(DATA)/exp_00243/tapes/discs_s1/frames.npy
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
SOURCE = $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))" --parent "$(abspath $(PARENT))" --tape "$(abspath $(TAPE))"

.PHONY: test inputs route check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_familiarity_*.py tests/test_spread_check.py tests/test_writer_train.py tests/test_suffix_*.py tests/test_shared_vision.py
inputs:
	cd ../dev && $(CPU) familiarity_inputs.py $(SOURCE)
route:
	cd ../dev && $(CPU) familiarity_run.py $(DEST) --parent "$(abspath $(PARENT))"
check:
	cd ../dev && $(CPU) familiarity_check.py $(SOURCE)
media:
	cd ../dev && $(CPU) familiarity_media.py $(DEST) --tape "$(abspath $(TAPE))"
run:
	$(MAKE) inputs
	$(MAKE) route
	$(MAKE) check
	$(MAKE) media
