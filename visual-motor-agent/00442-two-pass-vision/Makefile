# Task 00457. Train through two reconstructions and test ordinary feedback.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00442
VISION ?= $(DATA)/exp_00222
PARENT ?= $(DATA)/exp_00439
CONTROL ?= $(DATA)/exp_00440
FILTER ?= $(DATA)/exp_00441
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))"
SOURCE = --parent "$(abspath $(PARENT))" --vision "$(abspath $(VISION))"
REFERENCE = --control "$(abspath $(CONTROL))" --filter "$(abspath $(FILTER))"

.PHONY: test prepare train loop scores failures verify media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_twopass*.py tests/test_flatstrip*.py tests/test_cmdtexture*.py tests/test_manyblocks*.py tests/test_boardvision*.py tests/test_visionloop*.py
prepare:
	cd "$(DEV)" && $(CPU) twopass.py prepare $(BASE) --parent "$(abspath $(PARENT))" --control "$(abspath $(CONTROL))"
train:
	cd "$(DEV)" && $(GPU) twopass.py train $(BASE) $(SOURCE)
loop:
	cd "$(DEV)" && $(GPU) twopass_eval.py $(BASE) --control "$(abspath $(CONTROL))"
scores media:
	cd "$(DEV)" && $(CPU) twopass_$@.py $(BASE) $(REFERENCE)
failures:
	cd "$(DEV)" && $(CPU) flatstrip_failures.py $(BASE)
verify:
	cd "$(DEV)" && $(CPU) twopass_verify.py $(BASE) $(SOURCE) $(REFERENCE)
run:
	$(MAKE) prepare
	$(MAKE) train
	$(MAKE) loop
	$(MAKE) scores
	$(MAKE) failures
	$(MAKE) verify
	$(MAKE) media
