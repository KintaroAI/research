# Task 00220. Check the restored pair and labeled continuation before testing competition.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00205
PREVIOUS ?= $(DATA)/exp_00203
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
TRAIN = --out "$(DEST)" --tapes "$(abspath $(TAPES))" --previous "$(abspath $(PREVIOUS))"
EVAL = --out "$(DEST)" --mixed "$(abspath $(MIXED))"
REFERENCE := Base_s1 Base_s2 Known_s1 Known_s2
COMPARE := Plain_s1 Novel_s1 Plain_s2 Novel_s2
RUNS := $(REFERENCE) $(COMPARE)
SCORES := $(addprefix score_,$(RUNS))

.PHONY: test prepare parity labeled automatic score-control score-auto control tables check media $(RUNS) $(SCORES)
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_spare*.py tests/test_recruit*.py tests/test_orbit.py tests/test_learning_mask.py tests/test_fixed_mask*.py
prepare:
	mkdir -p "$(DEST)"
	test ! -e "$(DEST)/mask.bin" && test ! -e "$(DEST)/mask.json"
	cd ../dev && $(CPU) spare_model.py --out "$(DEST)"
parity:
	cd ../dev && $(GPU) spare_model.py
labeled:
	+$(MAKE) -j1 $(REFERENCE)
automatic:
	test -s "$(DEST)/skills_control.json"
	+$(MAKE) -j1 $(COMPARE)
$(RUNS):
	@mkdir "$(DEST)/$@"
	@cd ../dev && { $(GPU) spare.py $(TRAIN) --run $@ > "$(DEST)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }
score-control: $(addprefix score_,$(REFERENCE))
score-auto: $(addprefix score_,$(COMPARE))
$(SCORES):
	@cd ../dev && { $(CPU) spare_forecast.py $(EVAL) --run $(patsubst score_%,%,$@) > "$(DEST)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }
control:
	cd ../dev && $(CPU) spare_check.py $(TRAIN) --control-only
	cd ../dev && $(CPU) spare_eval.py $(EVAL) --previous "$(abspath $(PREVIOUS))" --control-only
	cd ../dev && $(CPU) spare_recount.py $(EVAL) --control-only
tables:
	cd ../dev && $(CPU) spare_check.py $(TRAIN)
	cd ../dev && $(CPU) spare_eval.py $(EVAL) --previous "$(abspath $(PREVIOUS))"
check:
	cd ../dev && $(CPU) spare_recount.py $(EVAL)
media:
	cd ../dev && $(CPU) spare_media.py $(EVAL) --images "$(abspath $(IMAGES))"
