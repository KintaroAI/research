# vm-00159, task 00173. Run make -j4 train with two idle GPUs.
DEV := ../dev
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00159
BW ?= $(DATA)/exp_00154
IMAGES ?= $(OUT)/images
RUNS := Four_s1 Eight_s1 Four_s2 Eight_s2
SEED = $(lastword $(subst _s, ,$@))
CARD = $(if $(filter 1,$(SEED)),0,1)
CLIP = $(if $(filter Eight_%,$@),8,4)
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) OMP_NUM_THREADS=8 $(TORCH) -Bu
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 ./venv/bin/python -Bu

.PHONY: train $(RUNS) status test
train: $(RUNS)

$(RUNS):
	@mkdir -p "$(OUT)"
	@mkdir "$(OUT)/$@" || { echo "Use a fresh OUT for a new run"; exit 1; }
	@cd $(DEV) && { $(GPU) latent_wm.py life --config configs/W1_discs.json --set env.renew=500 \
		--tokens 16 --block 8 --wide 1 --clip $(CLIP) --joint 1 --seed $(SEED) --steps 240000 --save_every 10000 \
		-o "$(OUT)/$@" > "$(OUT)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(OUT)/$@.status"; exit $$rc; }

status:
	@for run in $(RUNS); do \
		echo "$$run"; tail -n 1 "$(OUT)/$$run.log"; \
		if test -s "$(OUT)/$$run.status"; then echo "exit $$(cat "$(OUT)/$$run.status")"; fi; \
	done

test:
	$(MAKE) -C ../00156-video-prediction test
	cd $(DEV) && $(CPU) -m pytest -q -p no:cacheprovider tests/test_long_clip*.py

.PHONY: score score_s1 score_s2 tables check media
score: score_s1 score_s2

score_s1 score_s2:
	@cd $(DEV) && { $(GPU) clip_eval.py --experiment 159 --out "$(OUT)" --reference "$(BW)" --seed $(SEED) \
		$(if $(filter 1,$(FOLLOW)),--follow) > "$(OUT)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(OUT)/$@.status"; exit $$rc; }

tables:
	cd $(DEV) && $(CPU) long_clip_tables.py --out "$(OUT)" --reference "$(BW)" > "$(OUT)/tables.md.tmp" && mv "$(OUT)/tables.md.tmp" "$(OUT)/tables.md"

check:
	cd $(DEV) && $(CPU) long_clip_check.py --out "$(OUT)" --archive "$(DATA)"

media:
	cd $(DEV) && $(CPU) long_clip_media.py --out "$(OUT)" --images "$(IMAGES)"
