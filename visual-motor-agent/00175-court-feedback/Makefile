# Task 00189. Use a fresh OUT. Run train, score, tables, check, media in order.
ID := 00175
MODULE := progressive_wm
TRAIN := Ramp Always
FLAGS_Ramp := --curriculum ramp
FLAGS_Always := --curriculum always
LENGTH := 120000
SAVE := 10000
STEPS := 10000 20000 30000 40000 50000 60000 70000 80000 90000 100000 110000 120000
ARMS := Single Ramp Always
SHOW = $(ARMS) --steps $(wordlist 7,12,$(STEPS))
COMPARE := Ramp:Always Ramp:Single Always:Single
EXTRA_TESTS := tests/test_progressive_wm.py tests/test_two_block_train.py
include ../dev/court.mk

# Keep the historical run read-only. New readings go into this experiment.
.PHONY: reference reference_s1 reference_s2 schedule
score: reference
reference: reference_s1 reference_s2
reference_s1 reference_s2:
	@mkdir -p "$(OUT)"
	@old="$(DATA)/exp_00170/Sequence_s$(SEED)"; new="$(OUT)/Single_s$(SEED)"; \
		test -f "$$old/ckpt_00120000.pt" && { test -L "$$new" || ln -sT "$$old" "$$new"; } && test "$$old" -ef "$$new"
	@cd $(DEV) && { $(CPU) court_eval.py --out "$(OUT)" --run Single_s$(SEED) --steps $(STEPS) \
		--module latent_wm --device cpu --reference "$(BW)" > "$(OUT)/$@.log" 2>&1; \
		rc=$$?; echo $$rc > "$(OUT)/$@.status"; exit $$rc; }

check: schedule
schedule:
	cd $(DEV) && $(CPU) progressive_check.py "$(OUT)"
