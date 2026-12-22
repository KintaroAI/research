# Task 00349. Read the existing checkpoints and forecasts. No training.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00334
PARENT ?= $(DATA)/exp_00290
LETTER ?= $(DATA)/exp_00318
FRESH ?= $(DATA)/exp_00332
INTERLEAVE ?= $(DATA)/exp_00333
DEV ?= ../dev
PYTHON ?= ./venv/bin/python
SCORE_WORKERS ?= 8
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
SOURCE = --out "$(abspath $(OUT))" --parent "$(abspath $(PARENT))" --letter "$(abspath $(LETTER))" --fresh "$(abspath $(FRESH))" --interleave "$(abspath $(INTERLEAVE))"

.PHONY: test eval check media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_radiusread*.py tests/test_interleave*.py tests/test_fresh*.py tests/test_twokeys*.py tests/test_buffer*.py tests/test_return_*.py tests/test_bound*.py tests/test_veto*.py
eval:
	cd "$(DEV)" && $(CPU) radiusread_eval.py $(SOURCE) --workers $(SCORE_WORKERS)
check:
	cd "$(DEV)" && $(CPU) radiusread_check.py $(SOURCE) --workers $(SCORE_WORKERS)
media:
	cd "$(DEV)" && $(CPU) radiusread_media.py $(SOURCE)
run:
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) media
