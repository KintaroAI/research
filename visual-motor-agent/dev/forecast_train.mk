# Two independent seeds. Spread the arms evenly on the two cards.
DEV := ../dev
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_$(ID)
BW ?= $(DATA)/exp_00154
BASELINE ?= $(DATA)/exp_00161
IMAGES ?= $(OUT)/images
RUNS := $(foreach seed,1 2,$(addsuffix _s$(seed),$(TRAIN)))
SEED = $(lastword $(subst _s, ,$@))
CARD = $(if $(filter 1,$(SEED)),0,1)
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) OMP_NUM_THREADS=8 $(TORCH) -Bu
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 ./venv/bin/python -Bu
LENGTH ?= 60000
SAVE ?= 5000

.PHONY: train $(RUNS) status
train: $(RUNS)

$(RUNS):
	@mkdir -p "$(OUT)"
	@mkdir "$(OUT)/$@" || { echo "Use a fresh OUT for a new run"; exit 1; }
	@cd $(DEV) && { $(GPU) $(MODULE).py life --config configs/W1_discs.json --set env.renew=500 \
		--tokens 16 --block 8 --window 32 --wide 1 --clip 4 --joint 1 $(FLAGS_$(ARM)) \
		--seed $(SEED) --steps $(LENGTH) --save_every $(SAVE) -o "$(OUT)/$@" \
		> "$(OUT)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(OUT)/$@.status"; exit $$rc; }

status:
	@for run in $(RUNS); do \
		echo "$$run"; tail -n 1 "$(OUT)/$$run.log"; \
		if test -s "$(OUT)/$$run.status"; then echo "exit $$(cat "$(OUT)/$$run.status")"; fi; \
	done

include ../dev/forecast.mk
