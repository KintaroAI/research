# Task 00464. Matched frozen maze trials using temperature sampling.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00449
VISION ?= $(DATA)/exp_00444
PARENT ?= $(DATA)/exp_00448
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --parent "$(abspath $(PARENT))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
.PHONY: inputs test eval scores verify media run
inputs:
	cd "$(DEV)" && $(CPU) mazetemp.py $(BASE)
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_mazetemp*.py tests/test_mazecursor*.py tests/test_eight*.py tests/test_movingboard*.py tests/test_salience*.py tests/test_cursorblock*.py tests/test_square*.py
eval:
	cd "$(DEV)" && $(GPU) mazetemp_eval.py $(MODEL)
scores:
	cd "$(DEV)" && $(CPU) mazetemp_scores.py --out "$(abspath $(OUT))"
verify:
	cd "$(DEV)" && $(CPU) mazetemp_verify.py $(MODEL)
media:
	cd "$(DEV)" && $(CPU) mazetemp_media.py --out "$(abspath $(OUT))"
run:
	$(MAKE) inputs
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) verify
	$(MAKE) forward
	$(MAKE) media
.PHONY: forward
forward:
	cd "$(DEV)" && $(GPU) mazetemp_forward.py $(MODEL)
