# vm-00158, task 00172. Run make -j4 train with two idle GPUs.
DEV := ../dev
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00158
BW ?= $(DATA)/exp_00154
CLIPS ?= $(DATA)/exp_00156
FRAMES ?= $(DATA)/exp_00157
IMAGES ?= $(OUT)/images
SOURCES = --out "$(OUT)" --reference "$(BW)" --clips "$(CLIPS)" --frames "$(FRAMES)"
RUNS := Swap_s1 Eight_s1 Swap_s2 Eight_s2
SEED = $(lastword $(subst _s, ,$@))
CARD = $(if $(filter 1,$(SEED)),0,1)
CLIP = $(if $(filter Eight_%,$@),8,1)
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) OMP_NUM_THREADS=8 $(TORCH) -Bu
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 ./venv/bin/python -Bu

.PHONY: train $(RUNS) status test
train: $(RUNS)

$(RUNS):
	@mkdir -p "$(OUT)"
	@mkdir "$(OUT)/$@" || { echo "Use a fresh OUT for a new run"; exit 1; }
	@cd $(DEV) && { $(GPU) latent_wm.py life --config configs/W1_discs.json --set env.renew=500 \
		--tokens 16 --block 8 --wide 1 --clip $(CLIP) --joint 1 --seed $(SEED) --steps 60000 --save_every 5000 \
		-o "$(OUT)/$@" > "$(OUT)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(OUT)/$@.status"; exit $$rc; }

status:
	@for run in $(RUNS); do \
		echo "$$run"; tail -n 1 "$(OUT)/$$run.log"; \
		if test -s "$(OUT)/$$run.status"; then echo "exit $$(cat "$(OUT)/$$run.status")"; fi; \
	done

test:
	$(MAKE) -C ../00156-video-prediction test

.PHONY: score score_s1 score_s2 tables check media motion motion_s1 motion_s2
score: score_s1 score_s2

score_s1 score_s2:
	@cd $(DEV) && { $(GPU) clip_eval.py --experiment 158 --out "$(OUT)" --reference "$(BW)" --seed $(SEED) \
		$(if $(filter 1,$(FOLLOW)),--follow) > "$(OUT)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(OUT)/$@.status"; exit $$rc; }

tables:
	cd $(DEV) && $(CPU) clip_tables.py $(SOURCES) > "$(OUT)/tables.md.tmp" && mv "$(OUT)/tables.md.tmp" "$(OUT)/tables.md"

check:
	cd $(DEV) && $(CPU) clip_check.py "$(OUT)" "$(BW)" --clips "$(CLIPS)" --frames "$(FRAMES)"

media:
	cd $(DEV) && $(CPU) clip_media.py $(SOURCES) --images "$(IMAGES)"

motion: motion_s1 motion_s2
motion_s1 motion_s2:
	cd $(DEV) && $(GPU) clip_motion.py --out "$(OUT)" --seed $(SEED) --swapped

.PHONY: activity
activity:
	cd $(DEV) && $(CPU) clip_activity.py --out "$(OUT)" $(if $(filter 1,$(FOLLOW)),--follow)
