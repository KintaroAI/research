# Task 00238. Three-world forecasting from the same frozen visual weights.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00223
CACHE ?= $(OUT)/cache
VISION ?= $(DATA)/exp_00222
TAPES ?= $(DATA)/exp_00196
SHARED ?= $(DATA)/exp_00186
CORPUS ?= $(DATA)/exp_00219/src/input.txt
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CARD1 ?= 0
CARD2 ?= 1
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
DEST := $(abspath $(OUT))
ARGS = --out "$(DEST)" --corpus "$(abspath $(CORPUS))"
TRAIN = $(ARGS) --cache "$(abspath $(CACHE))" --vision "$(abspath $(VISION))"
EVAL = $(ARGS) --shared "$(abspath $(SHARED))" --vision "$(abspath $(VISION))"
TICKS ?= 0 6000 30000 60000 120000 150000 176000 178000 180000 210000 240000 242000 246000
.PHONY: test prepare parity run score verify

test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_four_bank.py tests/test_shared_vision.py tests/test_pages*.py tests/test_challenge*.py tests/test_printed*.py

prepare:
	cd ../dev && $(CPU) pages_inputs.py --cache "$(abspath $(CACHE))" --tapes "$(abspath $(TAPES))"

parity: parity1 parity2
parity%:
	cd ../dev && $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu pages_train.py $(TRAIN) --size 4 --seed $* --parity

run: train1 train2
train%:
	cd ../dev && $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu pages_train.py $(TRAIN) --size 4 --seed $*

score: score1 score2
verify: verify1 verify2
score% verify%:
	cd ../dev && $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu pages_eval.py $(EVAL) --size 4 --seed $* --tick $(TICKS) $(if $(findstring verify,$@),--verify)

ENDS ?= 180000 246000
.PHONY: tables check media
tables:
	cd ../dev && set -e; for end in $(ENDS); do \
	  $(CPU) pages_tables.py --out "$(DEST)" --end $$end; \
	done

check:
	cd ../dev && set -e; for end in $(ENDS); do \
	  $(CPU) pages_audit.py $(TRAIN) --size 4 --end $$end; \
	  $(CPU) pages_check.py $(ARGS) --shared "$(abspath $(SHARED))" --size 4 --end $$end; \
	done

media:
	cd ../dev && $(CPU) pages_media.py $(ARGS) --size 4 --cache "$(abspath $(CACHE))"
