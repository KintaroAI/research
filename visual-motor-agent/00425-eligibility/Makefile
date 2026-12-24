# Task 00440. Use a new output folder. The controls come from vm-00423 and vm-00424.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00425
VISION ?= $(DATA)/exp_00222
SQUARES ?= $(DATA)/exp_00411
PRACTICE ?= $(DATA)/exp_00423
BOOST ?= $(DATA)/exp_00424
CARD ?= 1
EVAL_CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
EVAL = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --practice "$(abspath $(PRACTICE))" --boost "$(abspath $(BOOST))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
.PHONY: Mean Trace test train audit verify eval scores media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cursortrace*.py tests/test_cursorboost*.py tests/test_cursorpractice*.py tests/test_cursorblock*.py tests/test_cursorfade*.py tests/test_cursorloop*.py tests/test_selfplay*.py tests/test_square*.py tests/test_salience*.py
train:
	$(MAKE) -j2 Mean Trace
Mean Trace:
	cd "$(DEV)" && $(GPU) cursortrace_train.py $(MODEL) --arm $@
audit:
	cd "$(DEV)" && $(GPU) cursortrace_verify.py --gpu $(MODEL)
verify:
	cd "$(DEV)" && $(CPU) cursortrace_verify.py $(BASE)
eval:
	cd "$(DEV)" && $(EVAL) cursortrace_eval.py $(MODEL) $(FOLLOW)
scores:
	cd "$(DEV)" && $(CPU) cursortrace_scores.py $(BASE) --parent "$(abspath $(SQUARES))"
	cd "$(DEV)" && $(CPU) cursortrace_stability.py $(BASE)
media:
	cd "$(DEV)" && $(CPU) cursortrace_media.py $(BASE)
run:
	$(MAKE) train
	$(MAKE) verify
	$(MAKE) audit
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) media
