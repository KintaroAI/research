# Task 00193. Use a fresh OUT. Run train, score, tables, check, media in order.
DEV := ../dev
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00179
BW ?= $(DATA)/exp_00170
IMAGES ?= $(OUT)/images
RUNS := Given_s1 Silent_s1 Given_s2 Silent_s2
SEED = $(lastword $(subst _s, ,$@))
CARD = $(if $(filter 1,$(SEED)),0,1)
COMMANDS = $(if $(filter Given_%,$@),1,0)
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) OMP_NUM_THREADS=8 $(TORCH) -Bu
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 ./venv/bin/python -Bu

.PHONY: train $(RUNS) status test
train: $(RUNS)

$(RUNS):
	@mkdir -p "$(OUT)"
	@mkdir "$(OUT)/$@" || { echo "Use a fresh OUT for a new run"; exit 1; }
	@cd $(DEV) && { $(GPU) camera_wm.py life --config configs/W1_breakout.json \
		--tokens 16 --block 8 --window 32 --commands $(COMMANDS) --wide 1 --clip 4 --joint 1 --seed $(SEED) --steps 120000 --save_every 10000 \
		-o "$(OUT)/$@" > "$(OUT)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(OUT)/$@.status"; exit $$rc; }

status:
	@for run in $(RUNS); do \
		echo "$$run"; tail -n 1 "$(OUT)/$$run.log"; \
		if test -s "$(OUT)/$$run.status"; then echo "exit $$(cat "$(OUT)/$$run.status")"; fi; \
	done

.PHONY: score score_s1 score_s2 tables check media
score: score_s1 score_s2
score_s1 score_s2:
	@cd $(DEV) && { $(CPU) court_camera.py --out "$(OUT)" --reference "$(BW)" --seed $(SEED) \
		$(if $(filter 1,$(FOLLOW)),--follow) > "$(OUT)/eval_s$(SEED).log" 2>&1; \
		rc=$$?; echo $$rc > "$(OUT)/eval_s$(SEED).status"; exit $$rc; }

tables:
	cd $(DEV) && $(CPU) court_camera.py --out "$(OUT)" --reference "$(BW)" --summary > "$(OUT)/tables.md.tmp" \
		&& mv "$(OUT)/tables.md.tmp" "$(OUT)/tables.md"

check:
	cd $(DEV) && $(CPU) court_camera.py --check --out "$(OUT)"

media:
	cd $(DEV) && $(CPU) court_camera_media.py --out "$(OUT)" --images "$(IMAGES)"

test:
	$(MAKE) -C ../00156-video-prediction test
	cd $(DEV) && $(CPU) -m pytest -q -p no:cacheprovider tests/test_camera*.py tests/test_court_camera*.py
