# Task 00451. Frozen open-loop predictions, one target at a time.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00436
PARENT ?= $(DATA)/exp_00435
VISION ?= $(DATA)/exp_00222
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --parent "$(abspath $(PARENT))"
.PHONY: test eval verify scores motion media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cursorhorizon*.py tests/test_cursorgrow*.py tests/test_cursorblock*.py tests/test_square*.py
eval:
	cd "$(DEV)" && $(GPU) cursorhorizon.py $(BASE) --vision "$(abspath $(VISION))"
verify:
	cd "$(DEV)" && $(CPU) cursorhorizon_verify.py $(BASE)
scores: OPTIONS = --vision "$(abspath $(VISION))"
scores motion media:
	cd "$(DEV)" && $(CPU) cursorhorizon_$@.py --out "$(abspath $(OUT))" $(OPTIONS)
run:
	$(MAKE) eval
	$(MAKE) verify
	$(MAKE) scores
	$(MAKE) motion
	$(MAKE) media
