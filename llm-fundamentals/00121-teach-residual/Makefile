PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00109/001_absence
SINGLE ?= $(ROOT)/exp_00111/001_single
MAP ?= $(ROOT)/exp_00120/001_residual
OUT ?= $(ROOT)/exp_00121/001_teach
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test run verify compare page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_teach_residual test_verify_teach
run: test
	$(PYTHON) -Bu ../dev/teach_residual.py "$(BASE)" "$(SINGLE)" "$(MAP)" "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/teach_score.py "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_teach.py "$(BASE)" "$(SINGLE)" "$(MAP)" "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_teach.py --compare "$(OUT)" "$(REPEAT)"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
