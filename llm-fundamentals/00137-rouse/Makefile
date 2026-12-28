PYTHON ?= python3
ROOT ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(ROOT)/exp_00137/001_rouse
PRIOR ?= $(ROOT)/exp_00135/001_arrivals
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test run verify compare
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_rouse
run: test
	$(PYTHON) -Bu ../dev/rouse.py "$(PRIOR)" "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_rouse.py "$(PRIOR)" "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_rouse.py --compare "$(OUT)" "$(REPEAT)"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
