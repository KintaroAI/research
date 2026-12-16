# vm-00161, task 00175. Run make -j6 train with two idle GPUs.
DEV := ../dev
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00161
BW ?= $(DATA)/exp_00154
IMAGES ?= $(OUT)/images
RUNS := Four_s1 Eight_s1 Sixteen_s1 Four_s2 Eight_s2 Sixteen_s2
SEED = $(lastword $(subst _s, ,$@))
CARD = $(if $(filter 1,$(SEED)),0,1)
BLOCK = $(if $(filter Four_%,$@),4,$(if $(filter Eight_%,$@),8,16))
WINDOW = $(if $(filter Four_%,$@),28,$(if $(filter Eight_%,$@),32,40))
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) OMP_NUM_THREADS=8 $(TORCH) -Bu
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 ./venv/bin/python -Bu

.PHONY: train $(RUNS) status test
train: $(RUNS)

$(RUNS):
	@mkdir -p "$(OUT)"
	@mkdir "$(OUT)/$@" || { echo "Use a fresh OUT for a new run"; exit 1; }
	@cd $(DEV) && { $(GPU) latent_wm.py life --config configs/W1_discs.json --set env.renew=500 \
		--tokens 16 --block $(BLOCK) --window $(WINDOW) --wide 1 --clip 4 --joint 1 --seed $(SEED) --steps 60000 --save_every 5000 \
		-o "$(OUT)/$@" > "$(OUT)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(OUT)/$@.status"; exit $$rc; }

status:
	@for run in $(RUNS); do \
		echo "$$run"; tail -n 1 "$(OUT)/$$run.log"; \
		if test -s "$(OUT)/$$run.status"; then echo "exit $$(cat "$(OUT)/$$run.status")"; fi; \
	done

MODULE := latent_wm
ARMS := Four Eight Sixteen
SHOW := $(ARMS)
COMPARE := Sixteen:Eight Four:Eight
include ../dev/forecast.mk
