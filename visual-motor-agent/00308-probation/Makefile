# Task 00323. Run in an empty OUT after task 00322.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00308
PARENT ?= $(DATA)/exp_00290
PRIOR ?= $(DATA)/exp_00306
CAL ?= $(DATA)/exp_00300
DELAY ?= $(DATA)/exp_00307
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))" --prior "$(abspath $(PRIOR))"
SOURCE = $(DEST) --parent "$(abspath $(PARENT))" --cal "$(abspath $(CAL))" --delay "$(abspath $(DELAY))"

.PHONY: test route check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_probation*.py tests/test_patience*.py tests/test_unbroken*.py tests/test_window*.py tests/test_familiarity*.py tests/test_spread_check.py
route:
	cd ../dev && $(CPU) probation_run.py $(SOURCE)
check:
	cd ../dev && $(CPU) probation_check.py $(SOURCE)
media:
	cd ../dev && $(CPU) probation_media.py $(DEST)
run:
	$(MAKE) route
	$(MAKE) check
	$(MAKE) media
