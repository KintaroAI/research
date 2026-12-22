# Task 00298. CPU only. Use an empty OUT and the listed archives.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00283
VISION ?= $(DATA)/exp_00222
SOURCE ?= $(DATA)/exp_00250
PARENT ?= $(DATA)/exp_00279
CROSSING ?= $(DATA)/exp_00282
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))" --crossing "$(abspath $(CROSSING))"
MODEL = $(DEST) --vision "$(abspath $(VISION))" --source "$(abspath $(SOURCE))"
WORLDS = A D Discs Stream

.PHONY: test forecasts $(WORLDS) scores check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_alignment_*.py tests/test_crossing_*.py tests/test_suffix_*.py tests/test_cross_*.py
forecasts: $(WORLDS)
$(WORLDS):
	cd ../dev && $(CPU) alignment_run.py $(MODEL) --world $@
scores:
	cd ../dev && $(CPU) alignment_scores.py $(DEST) --parent "$(abspath $(PARENT))"
check:
	cd ../dev && $(CPU) alignment_check.py $(MODEL) --parent "$(abspath $(PARENT))"
media:
	cd ../dev && $(CPU) alignment_media.py $(DEST)
run:
	$(MAKE) -j4 forecasts
	$(MAKE) scores
	$(MAKE) check
	$(MAKE) media
