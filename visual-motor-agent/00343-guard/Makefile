# Task 00358. Fresh output directory per horizon.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00343
PARENT ?= $(DATA)/exp_00290
CAL ?= $(DATA)/exp_00300
CARD ?= 1
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
DEV ?= ../dev
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_guard*.py tests/test_resident*.py tests/test_repack*.py tests/test_nearby*.py tests/test_circuit*.py tests/test_relative*.py tests/test_cede*.py tests/test_radiusread*.py tests/test_interleave*.py tests/test_fresh*.py tests/test_twokeys*.py tests/test_buffer*.py tests/test_return_*.py tests/test_retire*.py tests/test_tolerance*.py tests/test_bound*.py tests/test_vacant*.py tests/test_synapse*.py tests/test_veto*.py tests/test_competition*.py tests/test_absence*.py tests/test_steady*.py tests/test_packed*.py tests/test_writer*.py
RELATIVE ?= $(DATA)/exp_00337
NEARBY ?= $(DATA)/exp_00339
REPACK ?= $(DATA)/exp_00340
RESIDENT ?= $(DATA)/exp_00341
SOURCES = $(DEST) --relative "$(abspath $(RELATIVE))" --nearby "$(abspath $(NEARBY))" --repack "$(abspath $(REPACK))" --resident "$(abspath $(RESIDENT))" --parent "$(abspath $(PARENT))" --cal "$(abspath $(CAL))"
.PHONY: test route check media run
route:
	cd "$(DEV)" && $(CPU) guard_route.py $(SOURCES)
check:
	cd "$(DEV)" && $(CPU) guard_check.py $(SOURCES)
media:
	cd "$(DEV)" && $(CPU) guard_media.py $(SOURCES)
run:
	$(MAKE) route
	$(MAKE) check
	$(MAKE) media
