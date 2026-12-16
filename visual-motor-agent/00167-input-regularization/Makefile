# Task 00181. make -j4 train, make -j4 score, make tables check media probe.
ID := 00167
MODULE := regular_wm
TRAIN := Mask Jitter
FLAGS_Mask := --perturb mask
FLAGS_Jitter := --perturb jitter
ARMS = Eight="$(BASELINE)" $(TRAIN)
SHOW = $(ARMS)
COMPARE := Mask:Eight Jitter:Eight Mask:Jitter
EXTRA_TESTS := tests/test_regular*.py
include ../dev/forecast_train.mk
.PHONY: probe
probe:
	cd $(DEV) && $(CPU) regular_probe.py --out "$(OUT)" --baseline "$(BASELINE)"
