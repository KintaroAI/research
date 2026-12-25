# Task 00452. Board vision with matching clean targets in the two runs.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00437
VISION ?= $(DATA)/exp_00222
PARENT ?= $(DATA)/exp_00435
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --vision "$(abspath $(VISION))"
.PHONY: test prepare train eval scores verify media moves run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_boardvision*.py tests/test_shared_vision.py tests/test_cursorhorizon*.py tests/test_square*.py
prepare:
	cd "$(DEV)" && $(CPU) boardvision.py prepare $(BASE)
train:
	cd "$(DEV)" && $(GPU) boardvision.py train $(BASE)
eval:
	cd "$(DEV)" && $(GPU) boardvision_eval.py $(BASE)
scores media:
	cd "$(DEV)" && $(CPU) boardvision_$@.py --out "$(abspath $(OUT))"
verify:
	cd "$(DEV)" && $(CPU) boardvision_verify.py $(BASE)
moves:
	cd "$(DEV)" && $(CPU) boardvision_moves.py --out "$(abspath $(OUT))" --parent "$(abspath $(PARENT))"
run:
	$(MAKE) prepare
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) verify
	$(MAKE) media
	$(MAKE) moves
