# Task 00473. Open Discs at four Wan input sizes.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00458
WAN ?= $(DATA)/wan-2.1-0fad780a/vae
EXTRA ?= /tmp/vm446-libs
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env PYTHONPATH="$(abspath $(EXTRA))" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))"
SIZES ?= 64 128 192 256
.PHONY: setup fetch test source reconstruct scores verify media replay run
setup:
	cd "$(DEV)" && $(TORCH) -m pip install --target "$(abspath $(EXTRA))" --only-binary=:all: --no-compile -r wanboard_requirements.txt
fetch:
	cd "$(DEV)" && $(CPU) wanboard.py --fetch --wan "$(abspath $(WAN))"
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_wandiscs*.py tests/test_wanscale*.py tests/test_wanboard*.py tests/test_cross_discs*.py
source:
	cd "$(DEV)" && $(CPU) wandiscs.py $(BASE)
reconstruct replay:
	cd "$(DEV)" && set -e && for side in $(SIZES); do $(GPU) wandiscs.py $(BASE) --weights "$(abspath $(WAN))" --size $$side $(if $(filter replay,$@),--replay); done
scores verify media:
	cd "$(DEV)" && $(CPU) wandiscs_$@.py $(BASE)
run:
	$(MAKE) source
	$(MAKE) reconstruct
	$(MAKE) scores
	$(MAKE) verify
	$(MAKE) media
