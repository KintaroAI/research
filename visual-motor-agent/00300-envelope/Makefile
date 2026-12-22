# Task 00315. Run in an empty OUT.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00300
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
PARENT ?= $(DATA)/exp_00290
PRIOR ?= $(DATA)/exp_00299
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
SOURCE = $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))"
REFERENCE = --parent "$(abspath $(PARENT))" --prior "$(abspath $(PRIOR))"

.PHONY: test threshold inputs route check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_envelope_*.py tests/test_familiarity_*.py tests/test_spread_check.py tests/test_suffix_*.py tests/test_shared_vision.py
threshold:
	cd ../dev && $(CPU) envelope_threshold.py $(DEST) --discs "$(abspath $(DISCS))"
inputs:
	cd ../dev && $(CPU) envelope_inputs.py $(SOURCE)
route:
	cd ../dev && $(CPU) envelope_run.py $(DEST) $(REFERENCE)
check:
	cd ../dev && $(CPU) envelope_check.py $(SOURCE) $(REFERENCE)
media:
	cd ../dev && $(CPU) envelope_media.py $(DEST) --prior "$(abspath $(PRIOR))"
run:
	$(MAKE) threshold
	$(MAKE) inputs
	$(MAKE) route
	$(MAKE) check
	$(MAKE) media
