PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
TREE ?= $(ROOT)/exp_00101
FIXED ?= $(ROOT)/exp_00102
PRIOR ?= $(ROOT)/exp_00107
BASE ?= $(ROOT)/exp_00109/001_absence
SINGLE ?= $(ROOT)/exp_00111/001_single
MAP ?= $(ROOT)/exp_00120/001_residual
PAIRED ?= $(ROOT)/exp_00121/001_teach
OUT ?= $(ROOT)/exp_00122/001_natural
INPUTS = "$(TREE)" "$(FIXED)" "$(PRIOR)" "$(BASE)" "$(SINGLE)" "$(MAP)" "$(PAIRED)"
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test run verify compare page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_teach_residual test_natural_practice test_verify_natural
run: test
	$(PYTHON) -Bu ../dev/natural_practice.py $(INPUTS) "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/natural_score.py "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_natural.py $(INPUTS) "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_natural.py --compare "$(OUT)" "$(REPEAT)"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
