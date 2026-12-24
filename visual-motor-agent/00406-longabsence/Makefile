# Task 00421. Use an empty output directory.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00406
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
MILLION ?= $(DATA)/exp_00402
CARD ?= 0
DENSE_CARD ?= 1
EVAL_CARD ?= 1
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
DENSE = $(CUDA) CUDA_VISIBLE_DEVICES=$(DENSE_CARD) $(TORCH) -Bu
EVAL = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))"
SOURCE = $(MODEL) --million "$(abspath $(MILLION))"
START = $(SOURCE) --discs "$(abspath $(DISCS))"
.PHONY: train dense masked eval check checkdense checkmasked scores media test run
train: dense masked
dense:
	cd "$(DEV)" && $(DENSE) longabsence.py train $(START) --arm Ordinary
	cd "$(DEV)" && $(DENSE) longabsence.py train $(START) --arm Slow
masked:
	cd "$(DEV)" && $(GPU) longabsence.py train $(START) --arm Thirty
	cd "$(DEV)" && $(GPU) longabsence.py train $(START) --arm Random
eval:
	cd "$(DEV)" && $(EVAL) longabsence.py eval $(MODEL) $(FOLLOW)
check: checkdense checkmasked
checkdense:
	cd "$(DEV)" && $(DENSE) longabsence_check.py $(SOURCE) --arm Ordinary
	cd "$(DEV)" && $(DENSE) longabsence_check.py $(SOURCE) --arm Slow
checkmasked:
	cd "$(DEV)" && $(GPU) longabsence_check.py $(SOURCE) --arm Random
	cd "$(DEV)" && $(GPU) longabsence_check.py $(SOURCE) --arm Thirty
scores:
	cd "$(DEV)" && $(CPU) longabsence_recount.py $(DEST)
	cd "$(DEV)" && $(CPU) longabsence_scores.py $(DEST)
media:
	cd "$(DEV)" && $(CPU) longabsence_media.py $(DEST)
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_longabsence*.py tests/test_writebudget*.py tests/test_ratecontrol*.py tests/test_salience*.py
run:
	$(MAKE) -j2 train
	$(MAKE) eval
	$(MAKE) -j2 check
	$(MAKE) scores
	$(MAKE) media
