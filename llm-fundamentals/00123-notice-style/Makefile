PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00109/001_absence
SINGLE ?= $(ROOT)/exp_00111/001_single
OUT ?= $(ROOT)/exp_00123/001_notice
MIX ?= $(ROOT)/exp_00122/001_natural
INPUTS = "$(BASE)" "$(SINGLE)" "$(MIX)"
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test run verify compare page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_teach_residual test_notice_style test_verify_notice
run: test
	$(PYTHON) -Bu ../dev/notice_style.py $(INPUTS) "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/notice_score.py "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_notice.py $(INPUTS) "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_notice.py --compare "$(OUT)" "$(REPEAT)"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
