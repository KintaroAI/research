# Task 00371. Frozen routing diagnostic.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00356
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
CAL ?= $(DATA)/exp_00300
FRESH ?= $(DATA)/exp_00332
SCRAMBLE ?= $(DATA)/exp_00355
WORKERS ?= 8
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
SOURCE = --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))" --scramble "$(abspath $(SCRAMBLE))" --workers $(WORKERS)
BANK = --fresh "$(abspath $(FRESH))" --cal "$(abspath $(CAL))"
.PHONY: test inputs route check media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_smooth*.py tests/test_scramble*.py tests/test_isolate*.py tests/test_motiongate*.py tests/test_cohere*.py tests/test_relative*.py tests/test_cede*.py tests/test_veto*.py tests/test_buffer*.py
inputs:
	cd "$(DEV)" && $(CPU) smooth_inputs.py $(DEST) $(SOURCE)
route:
	cd "$(DEV)" && $(CPU) smooth_route.py $(DEST) $(BANK) --scramble "$(abspath $(SCRAMBLE))"
check:
	cd "$(DEV)" && $(CPU) smooth_check.py $(DEST) $(SOURCE) $(BANK)
media:
	cd "$(DEV)" && $(CPU) smooth_media.py $(DEST) --scramble "$(abspath $(SCRAMBLE))"
run:
	$(MAKE) inputs
	$(MAKE) route
	$(MAKE) check
	$(MAKE) media
