# Task 00461. Frozen video codec check. No generator or training.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00446
STREAM ?= $(DATA)/exp_00445
VISION ?= $(DATA)/exp_00444
WAN ?= $(DATA)/wan-2.1-0fad780a/vae
EXTRA ?= /tmp/vm446-libs
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env PYTHONPATH="$(abspath $(EXTRA))" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))"
INPUTS = $(BASE) --stream "$(abspath $(STREAM))" --vision "$(abspath $(VISION))"
.PHONY: setup fetch test reconstruct scores verify media run
setup:
	cd "$(DEV)" && $(TORCH) -m pip install --target "$(abspath $(EXTRA))" --only-binary=:all: --no-compile -r wanboard_requirements.txt
fetch:
	cd "$(DEV)" && $(CPU) wanboard.py --fetch --wan "$(abspath $(WAN))"
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_wanboard*.py tests/test_eight*.py tests/test_movingboard*.py
reconstruct:
	cd "$(DEV)" && $(GPU) wanboard.py $(INPUTS) --wan "$(abspath $(WAN))"
scores media:
	cd "$(DEV)" && $(CPU) wanboard_$@.py $(BASE)
verify:
	cd "$(DEV)" && $(CPU) wanboard_verify.py $(INPUTS)
run:
	$(MAKE) reconstruct
	$(MAKE) scores
	$(MAKE) verify
	$(MAKE) media
.PHONY: replay
replay:
	cd "$(DEV)" && $(GPU) wanboard_replay.py $(BASE) --vision "$(abspath $(VISION))" --wan "$(abspath $(WAN))"
