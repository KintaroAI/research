# Task 00419. Use an empty output directory.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00404
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
MILLION ?= $(DATA)/exp_00402
PILOT ?= $(DATA)/exp_00403
CARD ?= 0
DENSE_CARD ?= 1
EVAL_CARD ?= 1
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
OTHER = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))"
DENSE = $(CUDA) CUDA_VISIBLE_DEVICES=$(DENSE_CARD) $(TORCH) -Bu
SOURCE = $(MODEL) --million "$(abspath $(MILLION))" --pilot "$(abspath $(PILOT))"
.PHONY: train random dense eval check checkrandom checkdense prefix scores media test run
train: random dense
random:
	cd "$(DEV)" && $(GPU) ratecontrol.py $(SOURCE) --discs "$(abspath $(DISCS))" --arm Random
dense:
	cd "$(DEV)" && $(DENSE) ratecontrol.py $(SOURCE) --discs "$(abspath $(DISCS))" --arm Dense
eval:
	cd "$(DEV)" && $(OTHER) ratecontrol_eval.py $(MODEL) $(FOLLOW)
check: checkrandom checkdense prefix
prefix:
	cd "$(DEV)" && $(GPU) ratecontrol_prefix.py $(MODEL) --pilot "$(abspath $(PILOT))"
checkrandom:
	cd "$(DEV)" && $(GPU) ratecontrol_check.py $(SOURCE) --arm Random
checkdense:
	cd "$(DEV)" && $(DENSE) ratecontrol_check.py $(SOURCE) --arm Dense
scores:
	cd "$(DEV)" && $(CPU) ratecontrol_prefix.py $(DEST) --recount --pilot "$(abspath $(PILOT))"
	cd "$(DEV)" && $(CPU) ratecontrol_scores.py $(DEST)
media:
	cd "$(DEV)" && $(CPU) ratecontrol_media.py $(DEST)
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_ratecontrol*.py tests/test_salience*.py
run:
	$(MAKE) -j2 train
	$(MAKE) eval
	$(MAKE) -j2 check
	$(MAKE) scores
	$(MAKE) media
