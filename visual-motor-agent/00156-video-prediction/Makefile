# vm-00156, task 00170. Run "make -j4 train" once on two idle GPUs.
# Fresh directories protect live runs and previously saved checkpoints.
DEV := ../dev
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00156
REFERENCE ?= $(DATA)/exp_00154
RUNS := Clip_s1 Joint_s1 Clip_s2 Joint_s2
SEED = $(lastword $(subst _s, ,$@))
CARD = $(if $(filter 1,$(SEED)),1,0)
JOINT = $(if $(filter Joint_%,$@),1,0)
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) OMP_NUM_THREADS=8 $(TORCH) -Bu
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 ./venv/bin/python -Bu
BASE := --config configs/W1_discs.json --tokens 16 --block 8 --wide 1 --set env.renew=500
IMAGES ?= $(OUT)/images

.PHONY: train $(RUNS) test status score score_s1 score_s2
.PHONY: tables check media timing card0 card1
train: $(RUNS)

$(RUNS):
	@mkdir -p "$(OUT)"
	@mkdir "$(OUT)/$@" || { echo "Use a fresh OUT for a new run"; exit 1; }
	@cd $(DEV) && { $(GPU) latent_wm.py life $(BASE) --seed $(SEED) --clip 4 --joint $(JOINT) \
		--steps 60000 --save_every 5000 -o "$(OUT)/$@" > "$(OUT)/$@.log" 2>&1; \
		rc=$$?; echo $$rc > "$(OUT)/$@.status"; exit $$rc; }

# make -j2 score after training, or add FOLLOW=1 while the lives are running.
score: score_s1 score_s2

score_s1 score_s2:
	@cd $(DEV) && { $(GPU) clip_eval.py --out "$(OUT)" --reference "$(REFERENCE)" --seed $(SEED) $(if $(filter 1,$(FOLLOW)),--follow) \
		> "$(OUT)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(OUT)/$@.status"; exit $$rc; }

tables:
	cd $(DEV) && $(CPU) clip_tables.py --out "$(OUT)" --reference "$(REFERENCE)" > "$(OUT)/tables.md.tmp" \
		&& mv "$(OUT)/tables.md.tmp" "$(OUT)/tables.md"

check:
	cd $(DEV) && $(CPU) clip_check.py "$(OUT)" "$(REFERENCE)"

media:
	cd $(DEV) && $(CPU) clip_media.py --out "$(OUT)" --reference "$(REFERENCE)" --images "$(IMAGES)"

# On idle cards only. The timed prefixes use the same seed and discard their weights.
timing: card0 card1
card0: CARD = 0
card1: CARD = 1
card0 card1:
	cd $(DEV) && $(GPU) clip_cost.py "$(OUT)/timing/$@"

status:
	@for run in $(RUNS); do \
		echo "$$run"; tail -n 1 "$(OUT)/$$run.log"; \
		if test -e "$(OUT)/$$run.status"; then echo "exit $$(cat "$(OUT)/$$run.status")"; fi; \
	done

test:
	cd $(DEV) && env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 ./venv/bin/python -B -m pytest -p no:cacheprovider -q \
		tests/test_clip.py tests/test_clip_eval.py tests/test_block.py tests/test_block_more.py tests/test_echo_more.py tests/test_latent_wm.py
