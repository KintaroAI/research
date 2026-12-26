# Task 00471. Frozen Wan reconstruction with integer scaling.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00456
PARENT ?= $(DATA)/exp_00446
WAN ?= $(DATA)/wan-2.1-0fad780a/vae
EXTRA ?= /tmp/vm446-libs
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env PYTHONPATH="$(abspath $(EXTRA))" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))"
INPUTS = $(BASE) --parent "$(abspath $(PARENT))"
.PHONY: setup fetch test reconstruct scores verify media replay run
setup:
	cd "$(DEV)" && $(TORCH) -m pip install --target "$(abspath $(EXTRA))" --only-binary=:all: --no-compile -r wanboard_requirements.txt
fetch:
	cd "$(DEV)" && $(CPU) wanboard.py --fetch --wan "$(abspath $(WAN))"
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_wanscale*.py tests/test_wancursor*.py tests/test_wanboard*.py tests/test_eight*.py tests/test_movingboard*.py
reconstruct:
	cd "$(DEV)" && $(GPU) wanscale.py $(INPUTS) --weights "$(abspath $(WAN))"
replay:
	cd "$(DEV)" && $(GPU) wanscale.py $(INPUTS) --weights "$(abspath $(WAN))" --replay
scores media:
	cd "$(DEV)" && $(CPU) wanscale_$@.py $(INPUTS)
verify:
	cd "$(DEV)" && $(CPU) wanscale_verify.py $(INPUTS)
	cd "$(DEV)" && $(CPU) wanscale_native.py $(INPUTS)
run:
	$(MAKE) reconstruct
	$(MAKE) scores
	$(MAKE) verify
	$(MAKE) media
