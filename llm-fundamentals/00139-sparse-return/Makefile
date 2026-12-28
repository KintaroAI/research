PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(ROOT)/exp_00139/001_return
TREE ?= $(ROOT)/exp_00101
PRIOR ?= $(ROOT)/exp_00128/001_first
PAIRS ?= $(ROOT)/exp_00133/001_quiet
LIVE ?= $(ROOT)/exp_00135/001_arrivals
WORKERS ?= 32
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
.PHONY: test data run score page verify compare
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_return_text test_sparse_return test_return_score test_rouse test_invite_release test_live_arrivals test_prefix_agreement
data: test
	$(PYTHON) -Bu ../dev/return_text.py "$(TREE)" "$(PRIOR)" "$(PAIRS)" "$(OUT)"
run: data
	$(PYTHON) -Bu ../dev/sparse_return.py "$(LIVE)" "$(OUT)" "$(WORKERS)"
score:
	$(PYTHON) -Bu ../dev/return_score.py "$(OUT)"
	$(PYTHON) -Bu ../dev/return_detail.py "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/return_page.py "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_sparse_return.py "$(LIVE)" "$(OUT)" "$(TREE)" "$(PRIOR)" "$(PAIRS)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_sparse_return.py --compare "$(OUT)" "$(REPEAT)"
