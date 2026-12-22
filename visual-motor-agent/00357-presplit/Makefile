# Task 00372. Read the frozen recordings, independently of any new weight training.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00357
JOURNEY ?= $(DATA)/exp_00351
CIRCUIT ?= $(DATA)/exp_00338
RELATIVE ?= $(DATA)/exp_00337
NEARBY ?= $(DATA)/exp_00339
CAL ?= $(DATA)/exp_00300
PARENT ?= $(DATA)/exp_00290
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))" --journey "$(abspath $(JOURNEY))" --circuit "$(abspath $(CIRCUIT))"
SOURCE = --relative "$(abspath $(RELATIVE))" --nearby "$(abspath $(NEARBY))" --parent "$(abspath $(PARENT))" --cal "$(abspath $(CAL))"
.PHONY: test route check media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_presplit*.py tests/test_journey*.py tests/test_shuffles*.py tests/test_cohere*.py tests/test_guard*.py tests/test_circuit*.py tests/test_repack*.py tests/test_relative*.py tests/test_cede*.py tests/test_veto*.py tests/test_buffer*.py
route:
	cd "$(DEV)" && $(CPU) presplit_route.py $(DEST) $(SOURCE)
check:
	cd "$(DEV)" && $(CPU) presplit_check.py $(DEST) $(SOURCE)
media:
	cd "$(DEV)" && $(CPU) presplit_media.py $(DEST)
run:
	$(MAKE) route
	$(MAKE) check
	$(MAKE) media
