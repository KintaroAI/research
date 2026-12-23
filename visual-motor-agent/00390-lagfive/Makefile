# Task 00405. Measure the effect of delayed feedback on identical forecast times.
DEV ?= ../dev
SOURCE ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(SOURCE)/exp_00390
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DATASET = --out "$(abspath $(OUT))" --base "$(abspath $(SOURCE))"
.PHONY: eval test check media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_lagfive.py tests/test_five_eval.py tests/test_five_check.py tests/test_cross_scores.py tests/test_livefive_check.py
eval:
	mkdir -p "$(OUT)"
	cd "$(DEV)" && $(CPU) lagfive.py collect $(DATASET)
check:
	cd "$(DEV)" && $(CPU) lagfive.py check $(DATASET)
media:
	cd "$(DEV)" && $(CPU) lagfive.py media $(DATASET)
run:
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) media
