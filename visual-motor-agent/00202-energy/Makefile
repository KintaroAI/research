# Task 00217. Reproduce in an empty OUT. See README for the order of targets.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00202
PREVIOUS ?= $(DATA)/exp_00199
CONTROL ?= $(DATA)/exp_00201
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
TRAIN = $(ARGS) --tapes "$(abspath $(TAPES))"
EVAL = $(ARGS) --mixed "$(abspath $(MIXED))"
READ = $(EVAL) --control "$(abspath $(CONTROL))"
COLD := $(foreach r,A B C D E F,Cold$(r)_s1 Cold$(r)_s2)
WARM := $(subst Cold,Warm,$(COLD))
SCORES := $(addprefix score_,$(COLD) $(WARM))
LIST = cd ../dev && $(CPU) energy_select.py --out "$(DEST)" --list

.PHONY: test prepare parity train cold select warm score tables check media $(COLD) $(WARM) $(SCORES)
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_energy*.py tests/test_learning_mask*.py tests/test_fixed_mask*.py tests/test_auto_mask.py
prepare:
	mkdir -p "$(DEST)"
	test ! -e "$(DEST)/mask.bin" && test ! -e "$(DEST)/mask.json"
	cp "$(abspath $(PREVIOUS))/mask.bin" "$(abspath $(PREVIOUS))/mask.json" "$(DEST)/"
parity:
	cd ../dev && $(GPU) learning_mask_parity.py
train:
	+$(MAKE) cold
	+$(MAKE) select
	+$(MAKE) warm
cold:
	+$(MAKE) -j1 $(COLD)
select:
	cd ../dev && $(CPU) energy_select.py --out "$(DEST)"
warm:
	+runs=$$($(LIST) warm) && test -n "$$runs" && $(MAKE) -j1 $$runs
$(COLD) $(WARM):
	@mkdir "$(DEST)/$@"
	@cd ../dev && { $(GPU) energy.py $(TRAIN) --run $@ > "$(DEST)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }
score:
	+runs=$$($(LIST) score) && test -n "$$runs" && $(MAKE) $$runs
$(SCORES):
	@cd ../dev && { $(CPU) learning_mask_eval.py $(EVAL) --run $(patsubst score_%,%,$@) > "$(DEST)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }
tables:
	runs=$$($(LIST) all) && cd ../dev && $(CPU) energy_check.py $(TRAIN) --runs $$runs
	cd ../dev && $(CPU) energy_eval.py $(READ)
check:
	cd ../dev && $(CPU) energy_select.py --out "$(DEST)" --check
	cd ../dev && $(CPU) energy_recount.py $(READ)
media:
	cd ../dev && $(CPU) energy_media.py $(READ) --images "$(abspath $(IMAGES))"
