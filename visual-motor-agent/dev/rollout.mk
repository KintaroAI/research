# Matched Discs and Breakout runs. Each experiment sets ID, TRAIN, MODEL_*, FLAGS_*.
DEV := ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_$(ID)
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
PYTHON ?= ./venv/bin/python
WORLDS := discs court
CONFIG_discs := --config configs/W1_discs.json --set env.renew=500
CONFIG_court := --config configs/W1_breakout.json
READER_discs := forecast
READER_court := court
REF_discs := 00154
REF_court := 00170
LENGTH ?= 60000
SAVE ?= 5000
BLOCK ?= 8
WINDOW ?= 32
STEPS ?= 5000 10000 15000 20000 25000 30000 35000 40000 45000 50000 55000 60000
RUNS := $(foreach w,$(WORLDS),$(foreach s,1 2,$(addprefix $(w)/,$(addsuffix _s$(s),$(TRAIN)))))
SCORES := $(addprefix score/,$(RUNS) $(foreach w,$(WORLDS),$(foreach s,1 2,$(addprefix $(w)/,$(addsuffix _s$(s),$(EXITS))))))
WORLD = $(firstword $(subst /, ,$(patsubst score/%,%,$@)))
LABEL = $(notdir $@)
SEED = $(lastword $(subst _s, ,$(LABEL)))
ARM = $(firstword $(subst _s, ,$(LABEL)))
MODEL = $(MODEL_$(ARM))
SOURCE = $(if $(RUN_$(ARM)),$(RUN_$(ARM)),$(ARM))
CARD = $(if $(filter 1,$(SEED)),0,1)
DEST = $(abspath $(OUT))/$(WORLD)
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) OMP_NUM_THREADS=8 $(TORCH) -Bu
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
.PHONY: train score tables check media test $(RUNS) $(SCORES)
train: $(RUNS)
$(RUNS):
	@mkdir -p "$(DEST)"
	@mkdir "$(DEST)/$(LABEL)" || { echo "Choose a fresh OUT"; exit 1; }
	@cd $(DEV) && { $(GPU) $(MODEL).py life $(CONFIG_$(WORLD)) \
		--tokens 16 --block $(BLOCK) --window $(WINDOW) --wide 1 --clip 4 --joint 1 $(FLAGS_$(ARM)) \
		--seed $(SEED) --steps $(LENGTH) --save_every $(SAVE) -o "$(DEST)/$(LABEL)" \
		> "$(DEST)/$(LABEL).log" 2>&1; rc=$$?; echo $$rc > "$(DEST)/$(LABEL).status"; exit $$rc; }
score: $(SCORES)
$(SCORES):
	@cd $(DEV) && { $(CPU) $(READER_$(WORLD))_eval.py --out "$(DEST)" --run $(SOURCE)_s$(SEED) --label $(LABEL) \
		--steps $(STEPS) --module $(MODEL_$(SOURCE)) --device cpu --reference "$(DATA)/exp_$(REF_$(WORLD))" \
		$(if $(PASS_$(ARM)),--passes $(PASS_$(ARM))) $(if $(filter 1,$(FOLLOW)),--follow) \
		> "$(DEST)/score_$(LABEL).log" 2>&1; rc=$$?; echo $$rc > "$(DEST)/score_$(LABEL).status"; exit $$rc; }
tables check media:
	cd $(DEV) && $(CPU) rollout_report.py $@ --id $(ID) --data "$(DATA)" --out "$(abspath $(OUT))" --steps $(STEPS)
test:
	cd $(DEV) && $(CPU) -m pytest -q -p no:cacheprovider tests/test_rollout*.py $(EXTRA_TESTS)
