# Task 00406. One cold training life. Use an empty output directory.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00391
VISION ?= $(DATA)/exp_00222
CARD ?= 1
EVAL_CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
OTHER = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))"
.PHONY: inputs train eval trace gradient forecasts scores check media browser test run
inputs:
	mkdir -p "$(OUT)"
	cd "$(DEV)" && $(CPU) tencontest_inputs.py --out "$(abspath $(OUT))/stream"
train:
	cd "$(DEV)" && $(GPU) tencontest.py $(MODEL) --tape "$(abspath $(OUT))/stream"
eval:
	cd "$(DEV)" && $(OTHER) tencontest_eval.py $(MODEL) --workers 8 $(FOLLOW)
trace:
	cd "$(DEV)" && $(CPU) tencontest_check.py $(DEST)
gradient:
	cd "$(DEV)" && $(GPU) tencontest_grad.py $(MODEL) $(PREFIX)
forecasts:
	cd "$(DEV)" && $(OTHER) tencontest_verify.py $(MODEL) $(FOLLOW)
scores:
	cd "$(DEV)" && $(CPU) tencontest_scores.py $(DEST)
check: trace gradient forecasts scores
media:
	cd "$(DEV)" && $(CPU) tencontest_media.py $(DEST)
browser:
	cd "$(DEV)" && node tests/test_tencontest_browser.js "$(abspath $(OUT))/comparison.html"
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_tencontest*.py
run:
	$(MAKE) inputs
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) media
