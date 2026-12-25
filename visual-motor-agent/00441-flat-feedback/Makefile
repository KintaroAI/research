# Task 00456. Flatten the command squares after scoring each raw reconstruction.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00441
PARENT ?= $(DATA)/exp_00439
CONTROL ?= $(DATA)/exp_00440
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))"
SOURCE = --parent "$(abspath $(PARENT))"
REFERENCE = --control "$(abspath $(CONTROL))"

.PHONY: test prepare loop scores verify media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_flatstrip*.py tests/test_cmdtexture*.py tests/test_manyblocks*.py tests/test_boardvision*.py tests/test_visionloop*.py
prepare:
	cd "$(DEV)" && $(CPU) flatstrip.py prepare $(BASE) $(REFERENCE)
loop:
	cd "$(DEV)" && $(GPU) flatstrip.py loop $(BASE) $(SOURCE) $(REFERENCE)
scores media:
	cd "$(DEV)" && $(CPU) flatstrip_$@.py $(BASE) $(REFERENCE)
verify:
	cd "$(DEV)" && $(CPU) flatstrip_verify.py $(BASE) $(SOURCE) $(REFERENCE)
run:
	$(MAKE) prepare
	$(MAKE) loop
	$(MAKE) scores
	$(MAKE) verify
	$(MAKE) media
