# Two independent seeds. Spread the arms evenly on the two cards.
DEV := ../dev
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_$(ID)
BW ?= $(DATA)/exp_00170
BASELINE ?= $(DATA)/exp_00171
IMAGES ?= $(OUT)/images
RUNS := $(foreach seed,1 2,$(addsuffix _s$(seed),$(TRAIN)))
SEED = $(lastword $(subst _s, ,$@))
CARD = $(if $(filter 1,$(SEED)),0,1)
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) OMP_NUM_THREADS=8 $(TORCH) -Bu
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 ./venv/bin/python -Bu
LENGTH ?= 60000
SAVE ?= 5000
BLOCK ?= 8
WINDOW ?= 32

.PHONY: train $(RUNS) status
train: $(RUNS)

$(RUNS):
	@mkdir -p "$(OUT)"
	@mkdir "$(OUT)/$@" || { echo "Use a fresh OUT for a new run"; exit 1; }
	@cd $(DEV) && { $(GPU) $(MODULE).py life --config configs/W1_breakout.json \
		--tokens 16 --block $(BLOCK) --window $(WINDOW) --wide 1 --clip 4 --joint 1 $(FLAGS_$(ARM)) \
		--seed $(SEED) --steps $(LENGTH) --save_every $(SAVE) -o "$(OUT)/$@" \
		> "$(OUT)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(OUT)/$@.status"; exit $$rc; }

status:
	@for run in $(RUNS); do \
		echo "$$run"; tail -n 1 "$(OUT)/$$run.log"; \
		if test -s "$(OUT)/$$run.status"; then echo "exit $$(cat "$(OUT)/$$run.status")"; fi; \
	done

# EXITS holds extra labels whose RUN_<label> and PASS_<label> select an earlier exit.
STEPS ?= 5000 10000 15000 20000 25000 30000 35000 40000 45000 50000 55000 60000
LABELS := $(RUNS) $(foreach arm,$(EXITS),$(arm)_s1 $(arm)_s2)
SCORES := $(addprefix score_,$(LABELS))
LABEL = $(patsubst score_%,%,$@)
ARM = $(firstword $(subst _s, ,$(LABEL)))
RUN = $(if $(RUN_$(ARM)),$(RUN_$(ARM))_s$(SEED),$(LABEL))
READ = --out "$(OUT)" --arms $(ARMS) --compare $(COMPARE) --steps $(STEPS)

.PHONY: score $(SCORES) tables check media test
score: $(SCORES)
$(SCORES):
	@mkdir -p "$(OUT)"
	@cd $(DEV) && { $(CPU) court_eval.py --out "$(OUT)" --run $(RUN) --label $(LABEL) \
		--steps $(STEPS) --module $(MODULE) --device cpu --reference "$(BW)" \
		$(if $(PASS_$(ARM)),--passes $(PASS_$(ARM))) $(if $(filter 1,$(FOLLOW)),--follow) \
		> "$(OUT)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(OUT)/$@.status"; exit $$rc; }

tables:
	cd $(DEV) && $(CPU) court_tables.py $(READ) > "$(OUT)/tables.md.tmp" && mv "$(OUT)/tables.md.tmp" "$(OUT)/tables.md"

check:
	cd $(DEV) && $(CPU) court_check.py $(READ) --archive "$(DATA)"

media:
	cd $(DEV) && $(CPU) court_media.py --out "$(OUT)" --arms $(SHOW) --images "$(IMAGES)"

test:
	$(MAKE) -C ../00156-video-prediction test
	cd $(DEV) && $(CPU) -m pytest -q -p no:cacheprovider tests/test_court_eval.py tests/test_court_tables.py tests/test_court_check.py tests/test_court_media.py tests/test_breakout_resume.py $(EXTRA_TESTS)
