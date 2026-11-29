# Makefile for experiment vm-00131-learnable-tokens
#
# Task 00144 (the owner, 2026-11-28: "what is we make tokens itself to be leanable parameter ... at some point when we do
# backprop (lets assume without memory) we adjust these input tokens and weights, and then we actually use these adjusted
# tokens to get output tokens and repeat proccess - so it's a dreaming world as we had it but backprop changes input
# toknes which affect the output ... slow weights for the model and fast weights for the input tokens"; "we also at the
# end can check how model dreams in absent of learning ... how long it will dream (without learning) until everything is
# collapsed"): vm-00128's dreaming life (online.mix = 1, online.mix_live = 1, online.batch = 1) with input tokens that
# learn (online.tok = eta: the input vectors of the frame's tokens of the last 8 ticks carry an offset that takes a step
# against the update's gradient at it after every update; the next frame is dreamed from the corrected tokens).
# 60,000 ticks of life, then 2,200 ticks with the weights frozen (online.freeze_at) and the tokens still corrected, with
# a free dream of 200 ticks from the present window every 50 ticks (online.dreams). One seed an arm.
#
# The first lives (the loop as first built: the correction reaches the next tick's dream):
#   TB1a, TB1b, TB1c, TB1d   the court: eta .001, .003, .01, .03
#   TD1a, TD1b, TD1c         the discs: eta .001, .003, .01
# The second lives, added when the first were read (mine), with eta .03 where not said and with free dreams in the last
# 2,200 ticks of the life too (online.dreams_from):
#   TB1dR, TB1dR4            the court: the frame the model keeps of a tick made again from the corrected tokens, once
#                            and four times a tick (online.tok_again)
#   TB1dS, TB1dRS            the court with slow weights (ppo.lr .00003, a tenth): the loop as first built, and with
#                            the frame made again once
#   TD1d, TD1dR              the discs: the loop as first built, and with the frame made again once
#   TB1e, TD1e               the court and the discs with eta .1, the loop as first built (added when TD1d was read)
#   TD1d seed 2              another disc world (make runs SEEDS=2 ARMS=TD1d)
# The third lives (the owner, when TD1d's dream was seen: "nothing teaches model to compensate the absense of correction"):
# TD1d's life taken up again from its last weights for 20,000 ticks on its own disc world from the first tick, then frozen
# as the others (make runs TICKS=20000 ARMS="TD1dC TD1dZ1 TD1dZ2 TD1dZ3"):
#   TD1dC                    as it lived (the control: more life)
#   TD1dZ1, TD1dZ2, TD1dZ3   with rests (online.tok_rest = [p, k]: with chance p a tick begins 1..k ticks in which no token
#                            takes a step, while the weights learn as always): [.05, 8], [.1, 8], [.05, 16]
# Beside them, from their files: vm-00128's LB1, LD1 (the dream alone), vm-00130's FL1S, FLD1S (the dream with the fast
# weights), vm-00129's RALLB1 (the life that sees every pixel, without memory).
# GPUs: 0 = RTX 3090, 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID, under MPS.
# Outputs go to ~/data/research/visual-motor-agent/exp_00131/.
#
# Usage:
#   make runs CARD=0 ARMS="TB1a TB1b"   — the lives named, together on one card
#   make table                          — the README's tables (no GPU): the life, the ticks after the freeze, the free dreams
#   make images                         — images/errors.png, sheet_court.png, sheet_discs.png (no GPU)
#   make video                          — the world beside each life's picture (no GPU)
#   make frozen CARD=0                  — a look: TB1c's and TB1d's last weights, no weight step, other rules for the tokens
#   make frozen-discs CARD=0            — the same on TD1d's last weights; make looks reads both
#   Options: MPS= (no MPS daemon), SEEDS (1), TICKS (60000: the life; 2,200 ticks follow with the weights frozen)

DEV = ../dev
PY = ./venv/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00131
MPS ?= CUDA_MPS_PIPE_DIRECTORY=/tmp/claude-1000/mps_pipe
G = CUDA_DEVICE_ORDER=PCI_BUS_ID $(MPS)
CARD ?= 0
SEEDS ?= 1
TICKS ?= 60000
AFTER = 2200
COURT1 = TB1a TB1b TB1c TB1d
DISCS1 = TD1a TD1b TD1c
COURT2 = TB1dR TB1dR4 TB1dS TB1dRS TB1e
DISCS2 = TD1d TD1dR TD1e
DISCS3 = TD1dC TD1dZ1 TD1dZ2 TD1dZ3
COURT = $(COURT1) $(COURT2)
DISCS = $(DISCS1) $(DISCS2) $(DISCS3)
ARMS ?= $(COURT1) $(COURT2) $(DISCS1) $(DISCS2)
# the tokens' step
ETA_TB1a = 0.001
ETA_TB1b = 0.003
ETA_TB1c = 0.01
ETA_TD1a = 0.001
ETA_TD1b = 0.003
ETA_TD1c = 0.01
ETA_TB1e = 0.1
ETA_TD1e = 0.1
ETA = 0.03
# the frame made again from the corrected tokens, so many times a tick
AGAIN_TB1dR = 1
AGAIN_TB1dR4 = 4
AGAIN_TB1dRS = 1
AGAIN_TD1dR = 1
# slow weights
SLOW = --set ppo.lr=0.00003
MORE_TB1dS = $(SLOW)
MORE_TB1dRS = $(SLOW)
# TD1d's life taken up again from its last weights, with rests
INIT_D = --init $(OUT)/TD1d_s1/ckpt_final.bin
MORE_TD1dC = $(INIT_D)
MORE_TD1dZ1 = $(INIT_D) --set 'online.tok_rest=[0.05,8]'
MORE_TD1dZ2 = $(INIT_D) --set 'online.tok_rest=[0.1,8]'
MORE_TD1dZ3 = $(INIT_D) --set 'online.tok_rest=[0.05,16]'
CFG = configs/W1_breakout.json
CFG_D = configs/W1_discs.json
DREAM = --set online.mix=1 --set online.mix_live=1 --set online.batch=1 --set online.mix_record=160
KEEP = --set online.pred_score=1 --set online.pred_record=160 --set online.pred_every=20
END = --set online.steps=$$(($(TICKS) + $(AFTER))) --set online.freeze_at=$(TICKS) --set 'online.dreams=[50,200]'
# the second lives dream by themselves in the last 2,200 ticks of the life too
FROM = --set online.dreams_from=$$(($(TICKS) - $(AFTER)))
second = $(filter $(1),$(COURT2) $(DISCS2) $(DISCS3))
O = $(OUT)
RUNS = $(foreach a,$(ARMS),$(O)/$(a)_s1)
RUNS_COURT = $(foreach a,$(filter $(COURT),$(ARMS)),$(O)/$(a)_s1)
RUNS_DISCS = $(foreach a,$(filter $(DISCS),$(ARMS)),$(O)/$(a)_s1)
RUNS_AGAIN = $(foreach a,$(filter TB1dR TB1dR4 TB1dRS TD1dR,$(ARMS)),$(O)/$(a)_s1)
BESIDE_COURT = $(D)/exp_00128/LB1_s1 $(D)/exp_00130/FL1S_s1 $(D)/exp_00129/RALLB1_s1
BESIDE_DISCS = $(D)/exp_00128/LD1_s1 $(D)/exp_00130/FLD1S_s1

.PHONY: runs table looks images video frozen frozen-discs

# the lives named in ARMS, all at once on one card
runs:
	mkdir -p $(OUT)
	cd $(DEV) && for s in $(SEEDS); do \
	  $(foreach a,$(ARMS),{ [ -e $(OUT)/$(a)_s$$s/ckpt_final.bin ] || env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(PY) lifetime.py --config $(if $(filter $(a),$(DISCS)),$(CFG_D),$(CFG)) --seed $$s --set name=$(a) $(END) $(DREAM) --set online.tok=$(or $(ETA_$(a)),$(ETA)) $(if $(AGAIN_$(a)),--set online.tok_again=$(AGAIN_$(a))) $(if $(call second,$(a)),$(FROM)) $(MORE_$(a)) $(KEEP) -o $(OUT)/$(a)_s$$s > $(OUT)/$(a)_s$$s.log 2>&1; } & ) \
	done; wait

r = $(foreach a,$(1),$(O)/$(a)_s1)
THIRD = $(call r,$(DISCS3))

# the life (to the freeze): the picture's error, the things in the kept pictures, how far the painted paddle is behind; the
# frames made again; the ticks after the freeze (the weights frozen, the tokens still corrected); the free dreams; the lives
# taken up again: the picture by the ticks without correction, the things, the dreams
table:
	cd $(DEV) && $(PY) pred_show.py table $(RUNS) $(O)/TD1d_s2 && \
	  $(PY) pred_show.py things $(BESIDE_COURT) $(RUNS_COURT) $(BESIDE_DISCS) $(RUNS_DISCS) $(O)/TD1d_s2 && $(PY) pred_show.py trail $(BESIDE_COURT) $(RUNS_COURT) && \
	  $(PY) pred_show.py things $(RUNS_AGAIN) --frames post_frames.npz && \
	  $(PY) pred_show.py things $(RUNS) $(O)/TD1d_s2 --after && $(PY) pred_show.py things $(RUNS_AGAIN) --frames post_frames.npz --after && \
	  $(PY) pred_show.py dreams $(RUNS) && \
	  $(PY) pred_show.py rests $(call r,TD1dZ1 TD1dZ2 TD1dZ3) && $(PY) pred_show.py things $(THIRD) && $(PY) pred_show.py things $(THIRD) --after && \
	  $(PY) pred_show.py dreams $(THIRD)

# the looks with frozen weights, read from tick 200 on (after make frozen, and the same on TD1d's weights)
looks:
	cd $(DEV) && $(PY) pred_show.py looks $(OUT)/frozen

images:
	cd $(DEV) && $(PY) pred_show.py curves $(call r,TB1c TB1d TB1dRS TD1c TD1d) $(O)/TD1d_s2 -o $(CURDIR)/images/errors.png && \
	  $(PY) pred_show.py sheet $(D)/exp_00128/LB1_s1 $(D)/exp_00130/FL1S_s1 $(call r,TB1a TB1c TB1d TB1dR TB1dRS) -o $(CURDIR)/images/sheet_court.png && \
	  $(PY) pred_show.py sheet $(BESIDE_DISCS) $(call r,TD1c TD1d TD1dR TD1e) -o $(CURDIR)/images/sheet_discs.png && \
	  $(PY) pred_show.py dream_sheet $(O)/TD1d_s1 --nth 10 60 -o $(CURDIR)/images/dreams_discs.png && \
	  $(PY) pred_show.py dream_sheet $(call r,TD1dC TD1dZ1 TD1dZ3) --nth 20 --when life -o $(CURDIR)/images/dreams_rests.png

# the world beside each life's picture (the life's first 160 ticks, every 100th tick, and its last 160 ticks, the weights
# frozen there); the frames made again; true dreams beside the world as it went on
video:
	mkdir -p $(OUT)/videos
	cd $(DEV) && $(PY) pred_show.py video $(call r,TB1a TB1c TB1d TB1e TB1dR TB1dRS) --every 100 --head 160 --cols 3 -o $(OUT)/videos/tokens_court.mp4 && \
	  $(PY) pred_show.py video $(call r,TD1c TD1d TD1dR TD1e) --every 100 --head 160 --cols 2 -o $(OUT)/videos/tokens_discs.mp4 && \
	  $(PY) pred_show.py video $(call r,TB1dR TB1dR4 TB1dRS) --frames post_frames.npz --every 100 --head 160 --cols 3 -o $(OUT)/videos/made_again_court.mp4 && \
	  $(PY) pred_show.py dream_video $(O)/TD1d_s1 --pick 6 --length 60 --cols 1 -o $(OUT)/videos/dreams_discs.mp4 && \
	  $(PY) pred_show.py dream_video $(call r,TD1dC TD1dZ1 TD1dZ3) --pick 6 --length 60 --cols 3 -o $(OUT)/videos/dreams_rests.mp4 && \
	  $(PY) pred_show.py dream_video $(call r,TB1d TB1e TB1dRS) --when after --pick 6 --length 60 --cols 3 -o $(OUT)/videos/dreams_court.mp4

# a look made between the first and the second lives: the last weights of TB1c and TB1d with no weight step (ppo.lr = 0) on
# the court from its first tick for 2,200 ticks, the tokens corrected by other rules (step .03, .1, .3; the frame made
# again 0, 1 or 4 times a tick). Read with the life's reader from tick 200 on.
FROZEN = A0:0.03:0 A1:0.03:1 A4:0.03:4 B0:0.1:0 B1:0.1:1 B4:0.1:4 C0:0.3:0 C1:0.3:1
part = $(word $(2),$(subst :, ,$(1)))
frozen:
	mkdir -p $(OUT)/frozen
	cd $(DEV) && ( $(foreach f,TB1c TB1d,$(foreach r,$(FROZEN),{ [ -e $(OUT)/frozen/$(f)_$(call part,$(r),1)/ckpt_final.bin ] || env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(PY) lifetime.py --config $(CFG) --seed 1 --init $(OUT)/$(f)_s1/ckpt_final.bin --set name=$(f)_$(call part,$(r),1) --set ppo.lr=0 --set online.steps=$(AFTER) $(DREAM) --set online.tok=$(call part,$(r),2) --set online.tok_again=$(call part,$(r),3) --set online.pred_score=1 --set online.pred_record=160 --set online.pred_every=2 --set online.save_every=100000 -o $(OUT)/frozen/$(f)_$(call part,$(r),1) > $(OUT)/frozen/$(f)_$(call part,$(r),1).log 2>&1; } & )) wait )

# the same look on TD1d's last weights, its disc world from the first tick: the step as it lived (A0), .01 (L0), .1 (B0), no
# correction (Z0), the frame made again (A1)
FROZEN_D = A0:0.03:0 L0:0.01:0 B0:0.1:0 Z0:0:0 A1:0.03:1
frozen-discs:
	mkdir -p $(OUT)/frozen
	cd $(DEV) && ( $(foreach r,$(FROZEN_D),{ [ -e $(OUT)/frozen/TD1d_$(call part,$(r),1)/ckpt_final.bin ] || env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(PY) lifetime.py --config $(CFG_D) --seed 1 --init $(OUT)/TD1d_s1/ckpt_final.bin --set name=TD1d_$(call part,$(r),1) --set ppo.lr=0 --set online.steps=$(AFTER) $(DREAM) --set online.tok=$(call part,$(r),2) --set online.tok_again=$(call part,$(r),3) --set online.pred_score=1 --set online.pred_record=160 --set online.pred_every=2 --set online.save_every=100000 -o $(OUT)/frozen/TD1d_$(call part,$(r),1) > $(OUT)/frozen/TD1d_$(call part,$(r),1).log 2>&1; } & ) wait )
