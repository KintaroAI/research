# Task 00327. Run in an empty OUT.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00312
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
PARENT ?= $(DATA)/exp_00290
PRIOR ?= $(DATA)/exp_00311
TEMPO ?= $(DATA)/exp_00305
CAL ?= $(DATA)/exp_00300
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
REFS = $(DEST) --parent "$(abspath $(PARENT))" --cal "$(abspath $(CAL))"
SOURCE = $(REFS) --tempo "$(abspath $(TEMPO))" --prior "$(abspath $(PRIOR))" --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))" --workers 4

.PHONY: test inputs route check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_aligned*.py tests/test_retime*.py tests/test_tempo*.py tests/test_window*.py tests/test_envelope_*.py tests/test_familiarity_*.py tests/test_spread_check.py tests/test_shared_vision.py
inputs:
	cd ../dev && $(CPU) aligned_inputs.py $(DEST) --tempo "$(abspath $(TEMPO))" --prior "$(abspath $(PRIOR))" --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))" --workers 4
route:
	cd ../dev && $(CPU) aligned_run.py $(REFS) --prior "$(abspath $(PRIOR))"
check:
	cd ../dev && $(CPU) aligned_check.py $(SOURCE)
media:
	cd ../dev && $(CPU) aligned_media.py $(DEST)
run:
	$(MAKE) inputs
	$(MAKE) route
	$(MAKE) check
	$(MAKE) media
