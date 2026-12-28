PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00109/001_absence
SINGLE ?= $(ROOT)/exp_00111/001_single
OUT ?= $(ROOT)/exp_00120/001_residual
JOBS ?= 4
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1

.PHONY: test run verify compare
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_map_residual
run: test
	$(PYTHON) -Bu ../dev/map_residual.py "$(BASE)" "$(SINGLE)" "$(OUT)" $(JOBS)
verify:
	$(PYTHON) -Bu ../dev/verify_residual.py "$(BASE)" "$(SINGLE)" "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_residual.py --compare "$(OUT)" "$(REPEAT)"
