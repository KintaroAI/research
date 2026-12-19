# From vm-00197, vm-00198 or vm-00199. Routed uses Split as its second control.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_$(EXPERIMENT)
ORDINARY ?= $(DATA)/exp_00193
OTHER ?= $(DATA)/exp_00198
MIXED ?= $(DATA)/exp_00170
DEST := $(abspath $(OUT))
IMAGES ?= $(DEST)/images
DEV := ../dev
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
PYTHON ?= ./venv/bin/python
CARD ?= 0
THREADS ?= 4
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$(THREADS) OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
RUNS := $(ARM)_s1 $(ARM)_s2
SCORES := $(addprefix score_,$(RUNS))
ARGS = --out "$(DEST)" --arm $(ARM)
INPUTS = $(ARGS) --ordinary "$(abspath $(ORDINARY))"
COMPARE = $(INPUTS) --mixed "$(abspath $(MIXED))" $(if $(filter Split Routed,$(ARM)),--other "$(abspath $(OTHER))")

.PHONY: prepare parity train $(RUNS) score $(SCORES) tables check-training check media test
prepare:
ifeq ($(ARM),Routed)
	@mkdir -p "$(DEST)"
	@test ! -e "$(DEST)/mask.bin" && test ! -e "$(DEST)/mask.json"
	cp "$(abspath $(OTHER))/mask.bin" "$(abspath $(OTHER))/mask.json" "$(DEST)/"
else
	cd $(DEV) && $(CPU) fixed_mask.py --prepare --out "$(DEST)"
endif
parity:
	cd $(DEV) && $(GPU) fixed_mask_parity.py $(if $(filter Routed,$(ARM)),--routed)

train:
	+$(MAKE) -j1 $(RUNS)
$(RUNS):
	@mkdir "$(DEST)/$@" || { echo 'Use a fresh run directory'; exit 1; }
	@cd $(DEV) && { $(GPU) fixed_mask.py $(INPUTS) --seed $(patsubst $(ARM)_s%,%,$@) \
	    > "$(DEST)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }

score: $(SCORES)
$(SCORES):
	@cd $(DEV) && { $(CPU) fixed_mask_eval.py $(ARGS) --mixed "$(abspath $(MIXED))" \
	    --seed $(patsubst score_$(ARM)_s%,%,$@) $(if $(filter 1,$(FOLLOW)),--follow) \
	    > "$(DEST)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }

tables:
	cd $(DEV) && $(CPU) fixed_mask_eval.py $(COMPARE) --summary > "$(DEST)/tables.md.tmp" && mv "$(DEST)/tables.md.tmp" "$(DEST)/tables.md"
check-training:
	cd $(DEV) && $(CPU) fixed_mask_check.py $(INPUTS) $(if $(filter Routed,$(ARM)),--other "$(abspath $(OTHER))")
check: check-training
	cd $(DEV) && $(CPU) fixed_mask_recount.py $(COMPARE)
media:
	cd $(DEV) && $(CPU) fixed_mask_media.py $(COMPARE) --images "$(abspath $(IMAGES))"
test:
	cd $(DEV) && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cadence*.py tests/test_fixed_mask*.py
