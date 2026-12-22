# Task 00311. Start with an empty OUT.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00296
VISION ?= $(DATA)/exp_00222
PARENT ?= $(DATA)/exp_00290
FULL ?= $(DATA)/exp_00291
WORKERS ?= 8
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
INPUTS = $(DEST) --vision "$(abspath $(VISION))" --parent "$(abspath $(PARENT))" --full "$(abspath $(FULL))"

.PHONY: run test route scores check media
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_handoff_*.py tests/test_writer_train.py tests/test_spread*.py tests/test_shared_vision.py
route:
	cd ../dev && $(CPU) handoff_run.py $(INPUTS) --workers $(WORKERS)
scores:
	cd ../dev && $(CPU) handoff_scores.py $(DEST)
check:
	cd ../dev && $(CPU) handoff_check.py $(INPUTS)
media:
	cd ../dev && $(CPU) handoff_media.py $(DEST)
run:
	$(MAKE) route
	$(MAKE) scores
	$(MAKE) check
	$(MAKE) media
