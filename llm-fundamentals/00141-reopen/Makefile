PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(ROOT)/exp_00141/001_reopen
TREE ?= $(ROOT)/exp_00101
PRIOR ?= $(ROOT)/exp_00128/001_first
PAIRS ?= $(ROOT)/exp_00133/001_quiet
LIVE ?= $(ROOT)/exp_00135/001_arrivals
OLD ?= $(ROOT)/exp_00139/001_return
LAST ?= $(ROOT)/exp_00140/001_chance
WORKERS ?= 32
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
.PHONY: test data run score details page verify compare
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_return_text test_sparse_return test_return_score test_reopen test_reopen_score
data: test
	$(PYTHON) -Bu ../dev/reopen_text.py "$(TREE)" "$(PRIOR)" "$(PAIRS)" "$(OLD)" "$(LAST)" "$(OUT)"
run: data
	$(PYTHON) -Bu ../dev/reopen.py "$(LIVE)" "$(OUT)" "$(WORKERS)"
score:
	$(PYTHON) -Bu ../dev/reopen_score.py "$(OUT)"
details:
	$(PYTHON) -Bu ../dev/reopen_detail.py "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/reopen_page.py "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_reopen.py "$(LIVE)" "$(OUT)" "$(TREE)" "$(PRIOR)" "$(PAIRS)" "$(OLD)" "$(LAST)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_reopen.py --compare "$(OUT)" "$(REPEAT)"
