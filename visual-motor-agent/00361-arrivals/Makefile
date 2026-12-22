# Task 00376. Frozen routing diagnostic.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00361
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
CAL ?= $(DATA)/exp_00300
FRESH ?= $(DATA)/exp_00332
CEDE ?= $(DATA)/exp_00336
WORKERS ?= 24
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
SOURCE = --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))" --cede "$(abspath $(CEDE))" --workers $(WORKERS)
BANK = --fresh "$(abspath $(FRESH))" --cal "$(abspath $(CAL))"
.PHONY: test inputs route check media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_arrivals*.py tests/test_twice*.py tests/test_peak*.py tests/test_smooth*.py tests/test_scramble*.py tests/test_isolate*.py tests/test_motiongate*.py tests/test_cohere*.py tests/test_relative*.py tests/test_cede*.py tests/test_veto*.py tests/test_buffer*.py
inputs:
	cd "$(DEV)" && $(CPU) arrivals_inputs.py $(DEST) $(SOURCE)
route:
	cd "$(DEV)" && $(CPU) arrivals_route.py $(DEST) $(BANK)
check:
	cd "$(DEV)" && $(CPU) arrivals_check.py $(DEST) $(SOURCE) $(BANK)
media:
	cd "$(DEV)" && $(CPU) arrivals_media.py $(DEST)
run:
	$(MAKE) inputs
	$(MAKE) route
	$(MAKE) check
	$(MAKE) media
