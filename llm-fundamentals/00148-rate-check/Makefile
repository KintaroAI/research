PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00148/001_rate
CACHE ?= /tmp/tinystories-f146
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES := 0
export OMP_NUM_THREADS := 2
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 2
.PHONY: test preflight audit-pilot run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_crossed rate_check_test
preflight: test
	$(PYTHON) -Bu ../dev/rate_check.py setup "$(OUT)" "$(CACHE)"
	$(MAKE) audit-pilot
audit-pilot:
	$(PYTHON) -Bu ../dev/rate_check_verify.py pilot "$(OUT)" "$(CACHE)"
run:
	$(PYTHON) -Bu ../dev/rate_check.py train "$(OUT)" "$(CACHE)"
verify:
	$(PYTHON) -Bu ../dev/rate_check_verify.py verify "$(OUT)" "$(CACHE)"
page:
	$(PYTHON) -Bu ../dev/rate_check_page.py "$(OUT)"
