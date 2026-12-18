# Task 00207. Training and tape preparation share no writable files between jobs.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00193
PREVIOUS ?= $(DATA)/exp_00187
MIXED ?= $(DATA)/exp_00170
DEST := $(abspath $(OUT))
DEV := ../dev
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
PYTHON ?= ./venv/bin/python
CARD ?= 0
THREADS ?= 2
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$(THREADS) OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
ARMS := Short Long Tick Balance
SEEDS := 1 2
RUNS := $(foreach a,$(ARMS),$(addprefix $(a)_s,$(SEEDS)))
TAPES := $(foreach d,court discs,$(addprefix $(d)_s,$(SEEDS)))
LABEL = $(subst _, ,$@)
SEED = $(patsubst s%,%,$(word 2,$(LABEL)))

.PHONY: tapes train parity $(TAPES) $(RUNS)
tapes: $(TAPES)
train: $(RUNS)
parity:
	cd $(DEV) && $(GPU) cadence_parity.py

$(TAPES):
	cd $(DEV) && $(CPU) cadence_tape.py --out "$(DEST)" --domain $(word 1,$(LABEL)) --seed $(SEED)

$(RUNS):
	@mkdir "$(DEST)/$@" || { echo 'Use a fresh run directory'; exit 1; }
	@cd $(DEV) && { $(GPU) cadence.py --out "$(DEST)" --arm $(word 1,$(LABEL)) --seed $(SEED) \
	    > "$(DEST)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }
