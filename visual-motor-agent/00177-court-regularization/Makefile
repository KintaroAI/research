# Task 00191. Use a fresh OUT. Run train, score, tables, check, media in order.
ID := 00177
MODULE := regular_wm
TRAIN := Mask Jitter
FLAGS_Mask := --perturb mask
FLAGS_Jitter := --perturb jitter
ARMS = Eight="$(BASELINE)" $(TRAIN)
SHOW = $(ARMS)
COMPARE := Mask:Eight Jitter:Eight Mask:Jitter
EXTRA_TESTS := tests/test_regular*.py tests/test_court_perturb.py
include ../dev/court.mk
.PHONY: probe
probe:
	cd $(DEV) && $(CPU) court_perturb.py --out "$(OUT)" --baseline "$(BASELINE)"
