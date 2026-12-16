# vm-00170, task 00184. Run make -j4 train with two idle GPUs.
DEV := ../dev
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00170
BW ?= $(DATA)/exp_00154
IMAGES ?= $(OUT)/images
RUNS := Mixed_s1 Sequence_s1 Mixed_s2 Sequence_s2
SEED = $(lastword $(subst _s, ,$@))
CARD = $(if $(filter 1,$(SEED)),0,1)
DISCS ?= $(DATA)/exp_00159
SCHEDULE = $(if $(filter Mixed_%,$@),mixed,sequence)
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) OMP_NUM_THREADS=8 $(TORCH) -Bu
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 ./venv/bin/python -Bu

.PHONY: train $(RUNS) status test
train: $(RUNS)

$(RUNS):
	@mkdir -p "$(OUT)"
	@mkdir "$(OUT)/$@" || { echo "Use a fresh OUT for a new run"; exit 1; }
	@cd $(DEV) && { $(GPU) worlds_train.py --schedule $(SCHEDULE) \
		--steps 240000 --save_every 10000 --seed $(SEED) \
		--out "$(OUT)/$@" > "$(OUT)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(OUT)/$@.status"; exit $$rc; }

status:
	@for run in $(RUNS); do \
		echo "$$run"; tail -n 1 "$(OUT)/$$run.log"; \
		if test -s "$(OUT)/$$run.status"; then echo "exit $$(cat "$(OUT)/$$run.status")"; fi; \
	done

.PHONY: score score_s1 score_s2 tables check media
score: score_s1 score_s2
score_s1 score_s2:
	@cd $(DEV) && { $(CPU) worlds_eval.py --discs "$(DISCS)" --out "$(OUT)" --reference "$(BW)" --seed $(SEED) \
		$(if $(filter 1,$(FOLLOW)),--follow) > "$(OUT)/eval_s$(SEED).log" 2>&1; \
		rc=$$?; echo $$rc > "$(OUT)/eval_s$(SEED).status"; exit $$rc; }

tables:
	cd $(DEV) && $(CPU) worlds_eval.py --discs "$(DISCS)" --out "$(OUT)" --reference "$(BW)" --summary > "$(OUT)/tables.md.tmp" \
		&& mv "$(OUT)/tables.md.tmp" "$(OUT)/tables.md"

check:
	cd $(DEV) && $(CPU) worlds_check.py "$(OUT)" --discs "$(DISCS)"

media:
	cd $(DEV) && $(CPU) worlds_media.py --discs "$(DISCS)" --out "$(OUT)" --images "$(IMAGES)"

test:
	$(MAKE) -C ../00156-video-prediction test
	cd $(DEV) && $(CPU) -m pytest -q -p no:cacheprovider tests/test_worlds*.py
