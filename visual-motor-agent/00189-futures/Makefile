ID := 00189
TRAIN := Average Winner
MODEL_Average := futures_wm
MODEL_Winner := futures_wm
FLAGS_Average := --objective average
FLAGS_Winner := --objective winner
EXTRA_TESTS := tests/test_futures_eval.py
include ../dev/rollout.mk
.PHONY: distribution
distribution:
	cd $(DEV) && $(CPU) futures_eval.py --out "$(abspath $(OUT))"
.PHONY: distribution-check
distribution-check:
	cd $(DEV) && $(CPU) futures_eval.py --out "$(abspath $(OUT))" --check
