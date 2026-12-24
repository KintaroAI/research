# Task 00426. Choose a fresh output folder. Use the same cards as vm-00410.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00411
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
MILLION ?= $(DATA)/exp_00402
CURSOR ?= $(DATA)/exp_00407
SWITCH ?= $(DATA)/exp_00408
LETTERS ?= $(DATA)/exp_00410
CARD ?= 1
EVAL_CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
EVAL = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))"
START = $(MODEL) --million "$(abspath $(MILLION))" --discs "$(abspath $(DISCS))"
VERIFY = $(START) --parent "$(abspath $(CURSOR))"
.PHONY: prepare vision train verify eval check scores controls motion media test run
prepare:
	mkdir -p "$(OUT)"
	cd "$(DEV)" && $(CPU) square_train.py prepare $(DEST) --parent "$(abspath $(CURSOR))"
vision:
	mkdir -p "$(OUT)"
	cd "$(DEV)" && $(EVAL) square_vision.py $(MODEL)
train:
	cd "$(DEV)" && $(EVAL) square_train.py train $(START) --arm Slow
	cd "$(DEV)" && for arm in Ordinary Fresh Random Thirty; do $(GPU) square_train.py train $(START) --arm $$arm || exit 1; done
verify:
	cd "$(DEV)" && $(EVAL) square_verify.py $(VERIFY) --arm Slow
	cd "$(DEV)" && for arm in Ordinary Fresh Random Thirty; do $(GPU) square_verify.py $(VERIFY) --arm $$arm || exit 1; done
eval:
	cd "$(DEV)" && $(EVAL) square_eval.py eval $(MODEL)
check:
	cd "$(DEV)" && $(CPU) square_eval.py check $(DEST)
scores:
	cd "$(DEV)" && $(CPU) square_eval.py scores $(DEST)
controls:
	cd "$(DEV)" && $(CPU) square_compare.py controls $(DEST) --letters "$(abspath $(LETTERS))" --switch "$(abspath $(SWITCH))"
	cd "$(DEV)" && $(CPU) square_pairs.py $(DEST)
motion:
	cd "$(DEV)" && $(EVAL) square_compare.py motion $(MODEL) --letters "$(abspath $(LETTERS))"
media:
	cd "$(DEV)" && $(CPU) square_media.py $(DEST)
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_square*.py tests/test_command*.py tests/test_cursor*.py tests/test_salience*.py tests/test_ratecontrol*.py
run:
	$(MAKE) prepare
	$(MAKE) vision
	$(MAKE) train
	$(MAKE) verify
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) scores
	$(MAKE) controls
	$(MAKE) motion
	$(MAKE) media
