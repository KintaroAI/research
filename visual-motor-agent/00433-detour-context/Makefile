# Task 00448. Read-only evaluation of the final vm-00432 students.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00433
PARENT ?= $(DATA)/exp_00432
VISION ?= $(DATA)/exp_00222
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --parent "$(abspath $(PARENT))"
.PHONY: test inputs eval verify scores media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cursorfork*.py tests/test_cursorstretch*.py tests/test_cursorcold*.py tests/test_cursorblock*.py tests/test_cursorfade*.py tests/test_square*.py
inputs scores media:
	cd "$(DEV)" && $(CPU) cursorfork_$@.py $(BASE)
verify:
	cd "$(DEV)" && $(CPU) cursorfork_verify.py $(BASE) --vision "$(abspath $(VISION))"
eval:
	cd "$(DEV)" && $(GPU) cursorfork_eval.py $(BASE) --vision "$(abspath $(VISION))"
run:
	$(MAKE) inputs
	$(MAKE) eval
	$(MAKE) verify
	$(MAKE) scores
	$(MAKE) media
