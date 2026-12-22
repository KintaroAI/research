# Task 00304. CPU only. Use an empty OUT and the listed archives.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00289
VISION ?= $(DATA)/exp_00222
PARENT ?= $(DATA)/exp_00281
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))"

.PHONY: test forecasts scores check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_keys_*.py tests/test_events_*.py tests/test_alignment_*.py tests/test_crossing_*.py tests/test_suffix_*.py tests/test_cross_*.py
forecasts:
	cd ../dev && $(CPU) keys_model.py $(MODEL) --parent "$(abspath $(PARENT))"
scores:
	cd ../dev && $(CPU) keys_scores.py $(DEST) --parent "$(abspath $(PARENT))"
check:
	cd ../dev && $(CPU) keys_check.py $(MODEL) --parent "$(abspath $(PARENT))"
media:
	cd ../dev && $(CPU) keys_media.py --out "$(abspath $(OUT))" --parent "$(abspath $(PARENT))"
run:
	$(MAKE) forecasts
	$(MAKE) scores
	$(MAKE) check
	$(MAKE) media
