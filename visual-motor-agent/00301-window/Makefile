# Task 00316. Run in an empty OUT.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00301
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
TAPE ?= $(DATA)/exp_00243/tapes/discs_s1/frames.npy
PARENT ?= $(DATA)/exp_00290
PRIOR ?= $(DATA)/exp_00299
CAL ?= $(DATA)/exp_00300
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
REFS = $(DEST) --parent "$(abspath $(PARENT))" --cal "$(abspath $(CAL))"
SOURCE = $(REFS) --prior "$(abspath $(PRIOR))" --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))" --tape "$(abspath $(TAPE))"

.PHONY: test inputs route check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_window_*.py tests/test_envelope_*.py tests/test_familiarity_*.py tests/test_spread_check.py tests/test_shared_vision.py
inputs:
	cd ../dev && $(CPU) window_inputs.py $(SOURCE)
route:
	cd ../dev && $(CPU) window_run.py $(REFS)
check:
	cd ../dev && $(CPU) window_check.py $(SOURCE)
media:
	cd ../dev && $(CPU) window_media.py $(DEST) --cal "$(abspath $(CAL))"
run:
	$(MAKE) inputs
	$(MAKE) route
	$(MAKE) check
	$(MAKE) media
