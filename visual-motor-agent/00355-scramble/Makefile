# Task 00370. Frozen routing diagnostic.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00355
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
CAL ?= $(DATA)/exp_00300
FRESH ?= $(DATA)/exp_00332
CEDE ?= $(DATA)/exp_00336
ISOLATE ?= $(DATA)/exp_00353
WORKERS ?= 8
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
SOURCE = --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))" --cede "$(abspath $(CEDE))" --workers $(WORKERS)
BANK = --fresh "$(abspath $(FRESH))" --cal "$(abspath $(CAL))"
.PHONY: test inputs route check media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_scramble*.py tests/test_isolate*.py tests/test_motiongate*.py tests/test_cohere*.py tests/test_relative*.py tests/test_cede*.py tests/test_veto*.py tests/test_buffer*.py
inputs:
	cd "$(DEV)" && $(CPU) scramble_inputs.py $(DEST) $(SOURCE)
route:
	cd "$(DEV)" && $(CPU) scramble_route.py $(DEST) $(BANK)
check:
	cd "$(DEV)" && $(CPU) scramble_check.py $(DEST) $(SOURCE) $(BANK) --isolate "$(abspath $(ISOLATE))"
media:
	cd "$(DEV)" && $(CPU) scramble_media.py $(DEST)
run:
	$(MAKE) inputs
	$(MAKE) route
	$(MAKE) check
	$(MAKE) media
