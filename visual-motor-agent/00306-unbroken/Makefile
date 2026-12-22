# Task 00321. Run in an empty OUT.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00306
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
PARENT ?= $(DATA)/exp_00290
FULL ?= $(DATA)/exp_00291
CAL ?= $(DATA)/exp_00300
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
REFS = $(DEST) --parent "$(abspath $(PARENT))"  --cal "$(abspath $(CAL))"
SOURCE = $(REFS) --full "$(abspath $(FULL))" --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))" --workers 8

.PHONY: test inputs route check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_unbroken*.py tests/test_window*.py tests/test_envelope_*.py tests/test_familiarity_*.py tests/test_spread_check.py tests/test_shared_vision.py
inputs:
	cd ../dev && $(CPU) unbroken_inputs.py $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))" --workers 8
route:
	cd ../dev && $(CPU) unbroken_run.py $(REFS) --full "$(abspath $(FULL))"
check:
	cd ../dev && $(CPU) unbroken_check.py $(SOURCE)
media:
	cd ../dev && $(CPU) unbroken_media.py $(DEST)
run:
	$(MAKE) inputs
	$(MAKE) route
	$(MAKE) check
	$(MAKE) media
