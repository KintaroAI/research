PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(ROOT)/exp_00124/001_private
MIX ?= $(ROOT)/exp_00122/001_natural
INPUTS = "$(MIX)"
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test run verify compare page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_teach_residual test_private_style test_verify_private_style
run: test
	$(PYTHON) -Bu ../dev/private_style.py $(INPUTS) "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/private_score.py "$(MIX)" "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_private_style.py $(INPUTS) "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_private_style.py --compare "$(OUT)" "$(REPEAT)"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
