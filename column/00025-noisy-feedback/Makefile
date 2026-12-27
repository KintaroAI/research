PYTHON ?= python3
OUT ?= $(HOME)/data/research/column/exp_00025/001_noise
.PHONY: test run verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_noisy_feedback
run:
	$(PYTHON) -B ../dev/noisy_feedback.py --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_noisy_feedback.py "$(OUT)"
