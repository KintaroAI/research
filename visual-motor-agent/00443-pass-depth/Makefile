# Task 00458. Matched training and ordinary frozen feedback.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00443
VISION ?= $(DATA)/exp_00222
BASELINE ?= $(DATA)/exp_00442
FILTER ?= $(DATA)/exp_00441
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --baseline "$(abspath $(BASELINE))"
ARM ?= Noisy
ARGS = $(BASE) --arm $(ARM)

.PHONY: test train loop failures scores verify media report run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_passdepth*.py tests/test_twopass*.py tests/test_flatstrip*.py tests/test_cmdtexture*.py tests/test_manyblocks*.py tests/test_boardvision*.py tests/test_visionloop*.py
train:
	cd "$(DEV)" && $(GPU) passdepth.py $(ARGS) --vision "$(abspath $(VISION))"
loop:
	cd "$(DEV)" && $(GPU) passdepth_eval.py $(ARGS)
failures:
	cd "$(DEV)" && $(CPU) flatstrip_failures.py --out "$(abspath $(OUT))/$(ARM)"
scores:
	cd "$(DEV)" && $(CPU) passdepth_scores.py $(ARGS) --filter "$(abspath $(FILTER))"
verify:
	cd "$(DEV)" && $(CPU) passdepth_verify.py $(ARGS) --vision "$(abspath $(VISION))" --filter "$(abspath $(FILTER))"
media:
	cd "$(DEV)" && $(CPU) passdepth_media.py $(BASE)
report:
	cd "$(DEV)" && $(CPU) passdepth_report.py $(BASE)
run:
	$(MAKE) train loop failures scores verify ARM=Noisy
	$(MAKE) train loop failures scores verify ARM=Ten
	$(MAKE) report media
