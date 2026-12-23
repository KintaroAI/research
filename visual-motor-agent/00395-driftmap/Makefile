# Task 00410. CPU replay from the frozen spatial comparison.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00395
MAPS ?= $(DATA)/exp_00393
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
ARGS = $(DEST) --maps "$(abspath $(MAPS))"
.PHONY: eval check media test run
eval:
	mkdir -p "$(OUT)"
	cd "$(DEV)" && $(CPU) driftmap.py $(ARGS)
check:
	cd "$(DEV)" && $(CPU) driftmap_scores.py $(ARGS)
media:
	cd "$(DEV)" && $(CPU) driftmap_media.py $(DEST)
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_driftmap*.py
run:
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) media
