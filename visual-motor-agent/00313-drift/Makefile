# Task 00328. Run in an empty OUT.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00313
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
PARENT ?= $(DATA)/exp_00290
CAL ?= $(DATA)/exp_00300
PRIOR ?= $(DATA)/exp_00309
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))" --prior "$(abspath $(PRIOR))"
REFS = --parent "$(abspath $(PARENT))" --cal "$(abspath $(CAL))"
SOURCE = --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))" --workers 6

.PHONY: test inputs route check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_drift*.py tests/test_entry*.py tests/test_unbroken*.py tests/test_probation*.py tests/test_aligned*.py tests/test_retime*.py tests/test_shared_vision.py
inputs:
	cd ../dev && $(CPU) drift_inputs.py $(DEST) $(SOURCE)
route:
	cd ../dev && $(CPU) drift_run.py $(DEST) $(REFS)
check:
	cd ../dev && $(CPU) drift_check.py $(DEST) $(REFS) $(SOURCE)
media:
	cd ../dev && $(CPU) drift_media.py $(DEST)
run:
	$(MAKE) inputs
	$(MAKE) route
	$(MAKE) check
	$(MAKE) media
