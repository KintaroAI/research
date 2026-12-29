PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00143/001_crossed
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
.PHONY: test preflight run verify page sample
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_crossed
preflight: test
	$(PYTHON) -Bu ../dev/crossed_run.py preflight "$(OUT)"
run:
	$(PYTHON) -Bu ../dev/crossed_run.py train "$(OUT)"
	$(PYTHON) -Bu ../dev/crossed_run.py cue "$(OUT)"
	$(PYTHON) -Bu ../dev/crossed_run.py time "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_crossed.py "$(OUT)"
	$(PYTHON) -Bu ../dev/crossed_decode.py "$(OUT)/text-Cross-1431.pt" --verify
page:
	$(PYTHON) -Bu ../dev/crossed_page.py "$(OUT)"
sample:
	$(PYTHON) -Bu ../dev/crossed_decode.py "$(OUT)/text-Cross-1431.pt"
	$(PYTHON) -Bu ../dev/crossed_decode.py "$(OUT)/text-Cross-1432.pt"
