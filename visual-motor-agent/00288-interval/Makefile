# Task 00303. CPU only. Use an empty OUT and the listed archives.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00288
VISION ?= $(DATA)/exp_00222
SOURCE ?= $(DATA)/exp_00250
PARENT ?= $(DATA)/exp_00286
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))" --source "$(abspath $(SOURCE))"
WORLDS = Four Six Eight Ten Alternating Jitter

.PHONY: test forecasts $(WORLDS) scores check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_interval_*.py tests/test_events_*.py tests/test_alignment_*.py tests/test_crossing_*.py tests/test_suffix_*.py tests/test_cross_*.py
forecasts: $(WORLDS)
$(WORLDS):
	cd ../dev && $(CPU) interval_model.py $(MODEL) --world $@
scores:
	cd ../dev && $(CPU) interval_scores.py $(DEST) --parent "$(abspath $(PARENT))"
check:
	cd ../dev && $(CPU) interval_check.py $(MODEL) --parent "$(abspath $(PARENT))"
media:
	cd ../dev && $(CPU) interval_media.py --out "$(abspath $(OUT))"
run:
	$(MAKE) -j6 forecasts
	$(MAKE) scores
	$(MAKE) check
	$(MAKE) media
