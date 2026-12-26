# Task 00485. Mid-game dreams from real histories, with two frozen teachers.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00470
VISION ?= $(DATA)/exp_00451
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
PREVIOUS ?= $(DATA)/exp_00464
CONTINUED ?= $(DATA)/exp_00468
BASE = --out "$(abspath $(OUT))"
SOURCE = $(BASE) --previous "$(abspath $(PREVIOUS))" --continued "$(abspath $(CONTINUED))" --vision "$(abspath $(VISION))"
.PHONY: test eval scores verify media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_dreamcurve*.py tests/test_midream*.py tests/test_longdream*.py tests/test_paired*.py tests/test_wallpair*.py tests/test_mazecursor*.py tests/test_eight*.py
eval:
	cd "$(DEV)" && $(GPU) midream.py $(SOURCE)
scores:
	cd "$(DEV)" && $(CPU) midream_scores.py $(BASE)
verify:
	cd "$(DEV)" && $(CPU) midream_verify.py $(SOURCE)
media:
	cd "$(DEV)" && $(CPU) midream_media.py $(BASE)
run:
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) verify
	$(MAKE) media
