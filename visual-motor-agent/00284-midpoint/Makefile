# Task 00299. CPU only. Use an empty OUT and the listed archives.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00284
VISION ?= $(DATA)/exp_00222
SOURCE ?= $(DATA)/exp_00250
PARENT ?= $(DATA)/exp_00283
CROSSING ?= $(DATA)/exp_00282
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))" --crossing "$(abspath $(CROSSING))"
MODEL = $(DEST) --vision "$(abspath $(VISION))" --source "$(abspath $(SOURCE))"
WORLDS = Stream0 Stream1 Stream2 Stream3 A5 D5 A7 D7 A9 D9 Discs

.PHONY: test forecasts $(WORLDS) scores check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_midpoint_*.py tests/test_alignment_*.py tests/test_crossing_*.py tests/test_suffix_*.py tests/test_cross_*.py
forecasts: $(WORLDS)
$(WORLDS):
	cd ../dev && $(CPU) midpoint_model.py $(MODEL) --world $@
scores:
	cd ../dev && $(CPU) midpoint_scores.py $(DEST) --parent "$(abspath $(PARENT))"
check:
	cd ../dev && $(CPU) midpoint_check.py $(MODEL) --parent "$(abspath $(PARENT))"
media:
	cd ../dev && $(CPU) midpoint_media.py --out "$(abspath $(OUT))"
run:
	$(MAKE) -j11 forecasts
	$(MAKE) scores
	$(MAKE) check
	$(MAKE) media
