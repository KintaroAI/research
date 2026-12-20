# Task 00219. Train each shared state once, then branch without modifying the state.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00204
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
TRAIN = --out "$(DEST)" --tapes "$(abspath $(TAPES))"
EVAL = --out "$(DEST)" --mixed "$(abspath $(MIXED))"
RUNS := Base_s1 Plain_s1 Hunger_s1 Known_s1 Base_s2 Plain_s2 Hunger_s2 Known_s2
SCORES := $(addprefix score_,$(RUNS))

.PHONY: test prepare parity train score tables check media $(RUNS) $(SCORES)
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_recruit*.py tests/test_orbit.py tests/test_learning_mask.py tests/test_fixed_mask*.py
prepare:
	mkdir -p "$(DEST)"
	test ! -e "$(DEST)/mask.bin" && test ! -e "$(DEST)/mask.json"
	cd ../dev && $(CPU) recruit_model.py --out "$(DEST)"
parity:
	cd ../dev && $(GPU) recruit_model.py
train:
	+$(MAKE) -j1 $(RUNS)
$(RUNS):
	@mkdir "$(DEST)/$@"
	@cd ../dev && { $(GPU) recruit.py $(TRAIN) --run $@ > "$(DEST)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }
score: $(SCORES)
$(SCORES):
	@cd ../dev && { $(CPU) recruit_forecast.py $(EVAL) --run $(patsubst score_%,%,$@) > "$(DEST)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }
tables:
	cd ../dev && $(CPU) recruit_check.py $(TRAIN)
	cd ../dev && $(CPU) recruit_eval.py $(EVAL)
check:
	cd ../dev && $(CPU) recruit_recount.py $(EVAL)
media:
	cd ../dev && $(CPU) recruit_media.py $(EVAL) --images "$(abspath $(IMAGES))"
