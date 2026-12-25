# Task 00454. Single-pass training followed by matched frozen feedback.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00439
VISION ?= $(DATA)/exp_00222
PARENT ?= $(DATA)/exp_00437
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))"
.PHONY: test prepare train eval loop scores verify media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_manyblocks*.py tests/test_boardvision*.py tests/test_visionloop*.py
prepare:
	cd "$(DEV)" && $(CPU) manyblocks.py prepare $(BASE)
train:
	cd "$(DEV)" && $(GPU) manyblocks.py train $(BASE) --vision "$(abspath $(VISION))"
eval loop:
	cd "$(DEV)" && $(GPU) manyblocks_eval.py $@ $(BASE) --parent "$(abspath $(PARENT))"
scores media:
	cd "$(DEV)" && $(CPU) manyblocks_$@.py $(BASE)
verify:
	cd "$(DEV)" && $(CPU) manyblocks_verify.py $(BASE) --vision "$(abspath $(VISION))" --parent "$(abspath $(PARENT))"
run:
	$(MAKE) prepare
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) loop
	$(MAKE) scores
	$(MAKE) verify
	$(MAKE) media
