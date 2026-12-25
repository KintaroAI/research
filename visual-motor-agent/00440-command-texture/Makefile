# Task 00455. Compare three initial command displays with matched board and noise.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00440
PARENT ?= $(DATA)/exp_00439
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))"
SOURCE = --parent "$(abspath $(PARENT))"

.PHONY: test prepare loop scores verify media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cmdtexture*.py tests/test_manyblocks*.py tests/test_boardvision*.py tests/test_visionloop*.py
prepare:
	cd "$(DEV)" && $(CPU) cmdtexture.py prepare $(BASE) $(SOURCE)
loop:
	cd "$(DEV)" && $(GPU) cmdtexture.py loop $(BASE) $(SOURCE)
scores media:
	cd "$(DEV)" && $(CPU) cmdtexture_$@.py $(BASE)
verify:
	cd "$(DEV)" && $(CPU) cmdtexture_verify.py $(BASE) $(SOURCE)
run:
	$(MAKE) prepare
	$(MAKE) loop
	$(MAKE) scores
	$(MAKE) verify
	$(MAKE) media
