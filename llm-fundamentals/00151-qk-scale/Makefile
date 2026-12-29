PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00151/001_scale
CACHE ?= /tmp/tinystories-f146
BASE ?= $(HOME)/data/research/llm-fundamentals/exp_00148/001_rate
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES := 0
export OMP_NUM_THREADS := 2
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 2
.PHONY: test preflight run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_crossed rate_check_test qk_scale_test
preflight: test
	$(PYTHON) -Bu ../dev/qk_scale.py setup "$(OUT)" "$(CACHE)" "$(BASE)"
run:
	$(PYTHON) -Bu ../dev/qk_scale.py run "$(OUT)" "$(CACHE)" "$(BASE)"
verify:
	$(PYTHON) -Bu ../dev/qk_scale_verify.py "$(OUT)" "$(CACHE)" "$(BASE)"
page:
	$(PYTHON) -Bu ../dev/qk_scale_page.py "$(OUT)"
