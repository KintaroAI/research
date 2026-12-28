PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(ROOT)/exp_00140/001_chance
TREE ?= $(ROOT)/exp_00101
PRIOR ?= $(ROOT)/exp_00128/001_first
PAIRS ?= $(ROOT)/exp_00133/001_quiet
LIVE ?= $(ROOT)/exp_00135/001_arrivals
OLD ?= $(ROOT)/exp_00139/001_return
WORKERS ?= 32
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
.PHONY: test data run score details page verify compare
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_return_text test_sparse_return test_return_score test_second_chance test_chance_text test_chance_score
data: test
	$(PYTHON) -Bu ../dev/chance_text.py "$(TREE)" "$(PRIOR)" "$(PAIRS)" "$(OLD)" "$(OUT)"
run: data
	$(PYTHON) -Bu ../dev/second_chance.py "$(LIVE)" "$(OUT)" "$(WORKERS)"
score:
	$(PYTHON) -Bu ../dev/chance_score.py "$(OUT)"
details:
	$(PYTHON) -Bu ../dev/chance_detail.py "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/chance_page.py "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_second_chance.py "$(LIVE)" "$(OUT)" "$(TREE)" "$(PRIOR)" "$(PAIRS)" "$(OLD)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_second_chance.py --compare "$(OUT)" "$(REPEAT)"
