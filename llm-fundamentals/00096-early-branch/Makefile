PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00064
OUT ?= $(ROOT)/exp_00096
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: test recover run verify page
test:
	cd ../dev && F96_BASE="$(abspath $(BASE))" $(abspath $(PYTHON)) -B -m unittest -v test_early_branch test_return_access test_third_branch test_dream_check
recover run page:
	$(PYTHON) -Bu ../dev/early_branch.py $@ --base "$(BASE)" --out "$(OUT)"
verify:
	CUDA_VISIBLE_DEVICES= $(PYTHON) -B ../dev/verify_early_branch.py --base "$(BASE)" --out "$(OUT)"
.PHONY: scores
scores:
	$(PYTHON) -B ../dev/early_branch_scores.py "$(OUT)"
