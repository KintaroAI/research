# Task 00374. Frozen routing diagnostic.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00359
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
CAL ?= $(DATA)/exp_00300
FRESH ?= $(DATA)/exp_00332
SCRAMBLE ?= $(DATA)/exp_00355
SMOOTH ?= $(DATA)/exp_00356
PEAK ?= $(DATA)/exp_00358
WORKERS ?= 8
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
SOURCE = --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))" --scramble "$(abspath $(SCRAMBLE))" --smooth "$(abspath $(SMOOTH))" --workers $(WORKERS)
BANK = --fresh "$(abspath $(FRESH))" --cal "$(abspath $(CAL))"
.PHONY: test route check media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_twice*.py tests/test_peak*.py tests/test_smooth*.py tests/test_scramble*.py tests/test_isolate*.py tests/test_motiongate*.py tests/test_cohere*.py tests/test_relative*.py tests/test_cede*.py tests/test_veto*.py tests/test_buffer*.py
route:
	cd "$(DEV)" && $(CPU) twice_route.py $(DEST) $(BANK) --scramble "$(abspath $(SCRAMBLE))" --smooth "$(abspath $(SMOOTH))"
check:
	cd "$(DEV)" && $(CPU) twice_check.py $(DEST) $(SOURCE) $(BANK) --peak "$(abspath $(PEAK))"
media:
	cd "$(DEV)" && $(CPU) twice_media.py $(DEST) --peak "$(abspath $(PEAK))" --scramble "$(abspath $(SCRAMBLE))" --smooth "$(abspath $(SMOOTH))"
run:
	$(MAKE) route
	$(MAKE) check
	$(MAKE) media
