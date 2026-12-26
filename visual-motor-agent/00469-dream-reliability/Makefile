# Task 00484. Frozen dream reliability through continual learning.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00469
VISION ?= $(DATA)/exp_00451
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
PREVIOUS ?= $(DATA)/exp_00464
CONTINUED ?= $(DATA)/exp_00468
BASELINE ?= $(DATA)/exp_00454
BASE = --out "$(abspath $(OUT))"
SOURCE = $(BASE) --previous "$(abspath $(PREVIOUS))" --continued "$(abspath $(CONTINUED))" --baseline "$(abspath $(BASELINE))" --vision "$(abspath $(VISION))"
.PHONY: test eval scores verify media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_dreamcurve*.py tests/test_longdream*.py tests/test_paired*.py tests/test_wallpair*.py tests/test_mazecursor*.py tests/test_eight*.py
eval:
	cd "$(DEV)" && $(GPU) dreamcurve.py $(SOURCE)
scores:
	cd "$(DEV)" && $(CPU) dreamcurve_scores.py $(BASE)
	cd "$(DEV)" && $(CPU) dreamcurve_signals.py $(BASE)
verify:
	cd "$(DEV)" && $(CPU) dreamcurve_match.py $(SOURCE)
	cd "$(DEV)" && $(CPU) dreamcurve_verify.py $(SOURCE)
media:
	cd "$(DEV)" && $(CPU) dreamcurve_media.py $(BASE)
run:
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) verify
	$(MAKE) media
