# Task 00218. Resume the exact ColdC and ColdKnown prefixes at tick 60,000.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00203
PREVIOUS ?= $(DATA)/exp_00199
KNOWN ?= $(DATA)/exp_00201
JOINT ?= $(DATA)/exp_00202
TAPES ?= $(DATA)/exp_00196
MIXED ?= $(DATA)/exp_00170
DEST := $(abspath $(OUT))
IMAGES ?= $(DEST)/images
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
PYTHON ?= ./venv/bin/python
CARD ?= 0
THREADS ?= 4
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$(THREADS) OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
ARGS = --out "$(DEST)" --previous "$(abspath $(PREVIOUS))"
PREFIX = --joint "$(abspath $(JOINT))" --known "$(abspath $(KNOWN))"
TRAIN = $(ARGS) $(PREFIX) --tapes "$(abspath $(TAPES))"
EVAL = $(ARGS) --mixed "$(abspath $(MIXED))"
READ = $(EVAL) $(PREFIX)
RUNS := LongC_s1 LongKnown_s1 LongC_s2 LongKnown_s2
SCORES := $(addprefix score_,$(RUNS))

.PHONY: test prepare parity train score tables check media $(RUNS) $(SCORES)
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_joint_long*.py tests/test_energy*.py tests/test_learning_mask*.py tests/test_fixed_mask*.py tests/test_auto_mask.py
prepare:
	mkdir -p "$(DEST)"
	test ! -e "$(DEST)/mask.bin" && test ! -e "$(DEST)/mask.json"
	cp "$(abspath $(PREVIOUS))/mask.bin" "$(abspath $(PREVIOUS))/mask.json" "$(DEST)/"
parity:
	cd ../dev && $(GPU) learning_mask_parity.py
	cd ../dev && $(GPU) joint_long_parity.py
train:
	+$(MAKE) -j1 $(RUNS)
$(RUNS):
	@mkdir "$(DEST)/$@"
	@cd ../dev && { $(GPU) joint_long.py $(TRAIN) --run $@ > "$(DEST)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }
score: $(SCORES)
$(SCORES):
	@cd ../dev && { $(CPU) learning_mask_eval.py $(EVAL) --run $(patsubst score_%,%,$@) > "$(DEST)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }
tables:
	cd ../dev && $(CPU) joint_long_check.py $(TRAIN)
	cd ../dev && $(CPU) joint_long_eval.py $(READ)
check:
	cd ../dev && $(CPU) joint_long_recount.py $(READ)
media:
	cd ../dev && $(CPU) joint_long_media.py $(READ) --images "$(abspath $(IMAGES))"
