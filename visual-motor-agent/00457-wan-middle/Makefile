# Task 00472. Add the threefold cursor enlargement.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00457
PARENT ?= $(DATA)/exp_00446
PREVIOUS ?= $(DATA)/exp_00456
WAN ?= $(DATA)/wan-2.1-0fad780a/vae
EXTRA ?= /tmp/vm446-libs
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env PYTHONPATH="$(abspath $(EXTRA))" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))"
INPUTS = $(BASE) --parent "$(abspath $(PARENT))"
COMPARE = $(INPUTS) --previous "$(abspath $(PREVIOUS))"
.PHONY: setup fetch test reconstruct scores verify media replay run
setup:
	cd "$(DEV)" && $(TORCH) -m pip install --target "$(abspath $(EXTRA))" --only-binary=:all: --no-compile -r wanboard_requirements.txt
fetch:
	cd "$(DEV)" && $(CPU) wanboard.py --fetch --wan "$(abspath $(WAN))"
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_wanmiddle*.py tests/test_wanscale*.py tests/test_wancursor*.py tests/test_wanboard*.py tests/test_eight*.py tests/test_movingboard*.py
reconstruct:
	cd "$(DEV)" && $(GPU) wanscale.py --size 192 $(INPUTS) --weights "$(abspath $(WAN))"
replay:
	cd "$(DEV)" && $(GPU) wanscale.py --size 192 $(INPUTS) --weights "$(abspath $(WAN))" --replay
scores:
	cd "$(DEV)" && $(CPU) wanscale_scores.py $(COMPARE)
media:
	cd "$(DEV)" && $(CPU) wanmiddle_media.py $(COMPARE)
verify:
	cd "$(DEV)" && $(CPU) wanscale_verify.py $(COMPARE)
	cd "$(DEV)" && $(CPU) wanscale_native.py $(COMPARE)
run:
	$(MAKE) reconstruct
	$(MAKE) scores
	$(MAKE) verify
	$(MAKE) media
